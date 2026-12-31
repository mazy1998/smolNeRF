#!/usr/bin/env python3
"""Round 7 Controlled Entropy & Geometry Probes (strictly data/train_data.npz).

Adds two surgical flags on top of Round 6's clean untied NeuS MLP:
  1. --split_view : Separates geometry from directional appearance in the final layer!
       z_last = h @ W[L-1] + B[L-1] + g
       h_sdf  = sin(z_last)        -> view-independent SDF geometry!
       h_rgb  = sin(z_last + V)    -> view-dependent RGB color!
       Zero extra learned parameters; only 1 extra sin()!
  2. --k_layers   : Per-layer odd symmetric quantization levels, e.g. "67,45,41,43"
       calibrated from diag_r7_validate.py (Gauss-Newton + +-Delta/2 noise).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "r6_finale"))
import train_r6 as T6  # noqa: E402


class R7NeRF(nn.Module):
    def __init__(
        self,
        H: int,
        L: int,
        k_layers: list[int],
        k_io: int = 9025,
        w0: float = 20.0,
        view_mode: str = "full",
        split_view: bool = False,
    ):
        super().__init__()
        assert len(k_layers) == L, f"len(k_layers)={len(k_layers)} != L={L}"
        self.H = H
        self.L = L
        self.k_layers = list(k_layers)
        self.k_io = k_io
        self.w0 = w0
        self.view_mode = view_mode
        self.split_view = split_view
        self.render_head = "neus"

        self.register_buffer("ctr", torch.tensor(T6.CTR_NP, dtype=torch.float32))
        self.register_buffer("rad", torch.tensor(T6.RAD_NP, dtype=torch.float32))

        std0 = w0 / math.sqrt(3.0) * 0.45
        std_h = math.sqrt(6.0 / H)
        std_o = math.sqrt(6.0 / H) * 0.5

        self.A = T6.QWeight(torch.randn(3, H) * std0, k_io)
        self.b0 = T6.QWeight(torch.randn(H) * 0.5, k_io)
        self.Ws = nn.ModuleList([T6.QWeight((torch.rand(H, H) * 2 - 1) * std_h, k_layers[li]) for li in range(L)])
        self.bs = nn.ModuleList([T6.QWeight(torch.zeros(H), 95) for _ in range(L)])
        self.V = T6.QWeight(torch.randn(3, H) * 0.15, k_io) if view_mode == "full" else None
        self.Wout = T6.QWeight(torch.randn(H, 4) * std_o, k_io)
        self.bout = T6.QWeight(torch.tensor([0.5, 0.0, 0.0, 0.0]), k_io)
        self.log_beta = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))

    def hidden_params(self) -> list[T6.QWeight]:
        return list(self.Ws)

    def forward_field(self, x_raw: torch.Tensor, v_dir: torch.Tensor | None, qmode: str = "fp") -> torch.Tensor:
        x = (x_raw - self.ctr) / self.rad
        io_q = "hard" if qmode == "hard" else ("ste" if qmode == "ste" else "fp")
        g = torch.sin(x @ self.A.get(io_q) + self.b0.get(io_q))
        h = g
        V = self.V.get(io_q) if self.V is not None else None
        for k in range(self.L):
            pre = h @ self.Ws[k].get(qmode) + self.bs[k].get(io_q) + (g if k > 0 else 0.0)
            if k < self.L - 1:
                h = torch.sin(pre)
            else:
                if self.split_view and V is not None and v_dir is not None:
                    h_sdf = torch.sin(pre)
                    h_rgb = torch.sin(pre + v_dir @ V)
                    Wo = self.Wout.get(io_q)
                    bo = self.bout.get(io_q)
                    sdf = h_sdf @ Wo[:, :1] + bo[:1]
                    rgb = h_rgb @ Wo[:, 1:] + bo[1:]
                    return torch.cat([sdf, rgb], dim=-1)
                if V is not None and v_dir is not None:
                    pre = pre + v_dir @ V
                h = torch.sin(pre)
        return h @ self.Wout.get(io_q) + self.bout.get(io_q)


def render_rays_r7(model: R7NeRF, ro, rd, tn, tf, N: int, jitter: bool, qmode: str):
    M = ro.shape[0]
    if jitter:
        edges = torch.linspace(0.0, 1.0, N + 1, device=ro.device, dtype=ro.dtype)
        u = edges[:-1] + torch.rand(M, N, device=ro.device, dtype=ro.dtype) * (1.0 / N)
        t = tn[:, None] + u * (tf - tn)[:, None]
    else:
        u = (torch.arange(N, device=ro.device, dtype=ro.dtype) + 0.5) / N
        t = tn[:, None] + u[None, :] * (tf - tn)[:, None]
    pts = ro[:, None, :] + rd[:, None, :] * t[:, :, None]

    v_dir = None
    if model.V is not None:
        vn = rd / torch.linalg.norm(rd, dim=-1, keepdim=True).clamp(min=1e-6)
        v_dir = vn[:, None, :].expand(M, N, 3)

    out = model.forward_field(pts, v_dir, qmode=qmode)
    rgb_pts = torch.sigmoid(out[..., 1:])
    beta = torch.exp(model.log_beta.clamp(max=math.log(90.0)))
    phi = torch.sigmoid(beta * out[..., 0])
    phi_next = torch.cat([phi[:, 1:], torch.ones_like(phi[:, :1])], dim=-1)
    alpha = ((phi - phi_next) / (phi + 1e-5)).clamp(0.0, 1.0)
    log_om = torch.log((1.0 - alpha).clamp(min=1e-6))
    c = torch.cumsum(log_om, dim=-1)
    w = torch.exp(c - log_om) * alpha
    rgb = (w[..., None] * rgb_pts).sum(dim=1)
    acc = w.sum(dim=1)
    return rgb, acc


@torch.no_grad()
def eval_val_r7(model: R7NeRF, data: dict, device: torch.device, N: int = 64, qmode: str = "fp") -> float:
    imgs = data["val_imgs"]
    poses = data["val_poses"]
    focal = data["focal"]
    i0, j0 = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(i0 - T6.CENTER) / focal, -(j0 - T6.CENTER) / focal, -np.ones_like(i0)], -1).astype(np.float32)
    psnrs = []
    for v in range(len(imgs)):
        c2w = poses[v]
        rd = (dc @ c2w[:3, :3].T).reshape(-1, 3)
        ro = np.broadcast_to(c2w[:3, 3], rd.shape).copy()
        inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
        t1 = (T6.BMIN - ro) * inv
        t2 = (T6.BMAX - ro) * inv
        tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
        tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
        idx = np.where(tf > tn)[0]
        pred = np.zeros((10000, 3), dtype=np.float32)
        if len(idx) > 0:
            ro_t = torch.from_numpy(ro[idx]).to(device)
            rd_t = torch.from_numpy(rd[idx]).to(device)
            tn_t = torch.from_numpy(tn[idx]).to(device)
            tf_t = torch.from_numpy(tf[idx]).to(device)
            chunks = []
            for s in range(0, len(idx), 512):
                cr, _ = render_rays_r7(model, ro_t[s:s+512], rd_t[s:s+512], tn_t[s:s+512], tf_t[s:s+512], N=N, jitter=False, qmode=qmode)
                chunks.append(cr.cpu().numpy())
            pred[idx] = np.concatenate(chunks, 0)
        mse = float(np.mean((np.clip(pred, 0, 1).reshape(100, 100, 3) - imgs[v]) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=85)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--k_layers", default="49,49,49,49")
    ap.add_argument("--k_io", type=int, default=9025)
    ap.add_argument("--w0", type=float, default=20.0)
    ap.add_argument("--view_mode", choices=["none", "full"], default="full")
    ap.add_argument("--split_view", action="store_true")
    ap.add_argument("--val_count", type=int, default=12)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--bg_pen", type=float, default=1e-3)
    ap.add_argument("--fp_frac", type=float, default=0.72)
    ap.add_argument("--qat_mode", choices=["noise", "ste", "mixed"], default="mixed")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--use_all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

    k_layers = [int(x.strip()) for x in args.k_layers.split(",") if x.strip()]
    assert len(k_layers) == args.L

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = T6.get_device()
    data = T6.load_rays(use_all=args.use_all, val_count=args.val_count)

    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    rgb_all = torch.from_numpy(data["rgb"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    fg_mask = data["fg"][hit_idx]
    fg_idx_t = torch.from_numpy(np.where(fg_mask)[0]).to(device)
    bg_flag_all = torch.from_numpy((~fg_mask).astype(np.float32)).to(device)
    n_fg_tot = len(fg_idx_t)
    n_hit = len(hit_idx)

    model = R7NeRF(
        H=args.H, L=args.L, k_layers=k_layers, k_io=args.k_io,
        w0=args.w0, view_mode=args.view_mode, split_view=args.split_view,
    ).to(device)
    print(f"[{Path(args.save).stem}] dev={device} H={args.H} L={args.L} k_layers={k_layers} split_view={args.split_view} steps={args.steps} use_all={args.use_all}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)
    ema_params = {k: v.detach().clone() for k, v in model.named_parameters()} if args.ema > 0 else None

    step_fp = int(args.steps * args.fp_frac)
    step_mid = int(args.steps * min(0.95, args.fp_frac + (1.0 - args.fp_frac) * 0.5))
    synced = False
    best_q = -1e9
    best_fp = -1e9
    best_state = None
    t0 = time.time()

    for step in range(1, args.steps + 1):
        fg_frac = max(0.0, 0.40 * (1.0 - step / (args.steps * 0.45)))
        n_fg = int(args.batch * fg_frac)
        if n_fg > 0:
            idx = torch.cat([
                fg_idx_t[torch.randint(0, n_fg_tot, (n_fg,), device=device)],
                torch.randint(0, n_hit, (args.batch - n_fg,), device=device),
            ])
        else:
            idx = torch.randint(0, n_hit, (args.batch,), device=device)

        if step <= step_fp:
            qmode = "fp"
        else:
            if not synced:
                for wq in model.hidden_params():
                    wq.set_best_scale_mse()
                synced = True
            qmode = ("noise" if step <= step_mid else "ste") if args.qat_mode == "mixed" else args.qat_mode

        rgb_p, acc = render_rays_r7(model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx], N=64, jitter=True, qmode=qmode)
        loss = F.mse_loss(rgb_p, rgb_all[idx])
        if args.bg_pen > 0:
            loss = loss + args.bg_pen * ((acc * bg_flag_all[idx]) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if ema_params is not None and step >= int(step_fp * 0.5):
            if step == int(step_fp * 0.5):
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        ema_params[k].copy_(v.detach())
            else:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        ema_params[k].mul_(args.ema).add_(v.detach(), alpha=1.0 - args.ema)

        if step == 1 or step == step_fp or step == step_mid or step % args.eval_every == 0 or step == args.steps:
            p_fp = eval_val_r7(model, data, device, N=64, qmode="fp")
            p_q = eval_val_r7(model, data, device, N=64, qmode="hard")
            p_ema = -1.0
            use_ema = False
            if ema_params is not None and step > step_fp:
                bak = {k: v.detach().clone() for k, v in model.named_parameters()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(ema_params[k])
                p_ema = eval_val_r7(model, data, device, N=64, qmode="hard")
                if p_ema > p_q:
                    use_ema = True
                else:
                    with torch.no_grad():
                        for k, v in model.named_parameters():
                            v.copy_(bak[k])
            cur_q = p_ema if use_ema else p_q
            if p_fp > best_fp:
                best_fp = p_fp
            if cur_q > best_q:
                best_q = cur_q
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            extra = f" ema={p_ema:.2f}" if p_ema > 0 else ""
            beta_v = math.exp(min(model.log_beta.item(), math.log(90.0)))
            print(f"  step {step:5d}/{args.steps} [{qmode:5s}] loss={loss.item():.5f} fp={p_fp:.2f} q={p_q:.2f}{extra} beta={beta_v:.1f} ({time.time()-t0:.1f}s)", flush=True)
            if use_ema:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(bak[k])

    final_ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ema_params is not None:
        for k, v in ema_params.items():
            final_ema_state[k] = v.detach().cpu().clone()

    sp = Path(args.save)
    sp.parent.mkdir(parents=True, exist_ok=True)
    args_dict = vars(args).copy()
    args_dict["k_layers"] = k_layers
    torch.save({
        "state": best_state,
        "final_ema_state": final_ema_state,
        "args": args_dict,
        "best_q": best_q,
        "best_fp": best_fp,
    }, sp)
    print(f"SAVED {sp}: best_fp={best_fp:.3f} dB | best_q={best_q:.3f} dB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
