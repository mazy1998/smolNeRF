#!/usr/bin/env python3
"""Round 9 Track 1: Superposition HashedNet Trainer (`A2` + `B1`).

Supports:
  --superpos_mode none           : standard HashedNet
  --superpos_mode transpose      : W = W_base + alpha * W_base.transpose(1, 2)
  --superpos_mode roll_transpose : W = W_base + alpha * roll(W_base, 1, 0).transpose(1, 2)

Folds 1/sqrt(1+alpha^2) into initial bucket std so initial layer variance stays matched.
Strictly reads data/train_data.npz.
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


class SuperposHashedNeRF(T6.R4NeRF):
    def __init__(self, superpos_mode: str = "transpose", alpha: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        assert superpos_mode in ("none", "transpose", "roll_transpose")
        self.superpos_mode = superpos_mode
        self.alpha = float(alpha) if superpos_mode != "none" else 0.0
        if self.alpha != 0.0:
            with torch.no_grad():
                self.Ws[0].w.mul_(1.0 / math.sqrt(1.0 + self.alpha * self.alpha))

    def forward_field(self, x_raw: torch.Tensor, v_dir: torch.Tensor | None, qmode: str = "fp") -> torch.Tensor:
        x = (x_raw - self.ctr) / self.rad
        io_q = "hard" if qmode == "hard" else ("ste" if qmode == "ste" else "fp")
        g = torch.sin(x @ self.A.get(io_q) + self.b0.get(io_q))
        h = g
        bucket = self.Ws[0].get(qmode)
        W_all = (bucket[self.h_idx] * self.h_sgn).view(self.L, self.H, self.H)
        if self.superpos_mode == "transpose" and self.alpha != 0.0:
            W_all = W_all + self.alpha * W_all.transpose(1, 2)
        elif self.superpos_mode == "roll_transpose" and self.alpha != 0.0:
            W_all = W_all + self.alpha * torch.roll(W_all, 1, dims=0).transpose(1, 2)
        for k in range(self.L):
            pre = h @ W_all[k] + self.bs[k].get(io_q) + (g if k > 0 else 0.0)
            h = torch.sin(pre)
        return h @ self.Wout.get(io_q) + self.bout.get(io_q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=40)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--hash_K", type=int, default=1185)
    ap.add_argument("--k_hid", type=int, default=49)
    ap.add_argument("--k_io", type=int, default=925)
    ap.add_argument("--w0", type=float, default=20.0)
    ap.add_argument("--superpos_mode", choices=["none", "transpose", "roll_transpose"], default="transpose")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--bg_pen", type=float, default=1e-3)
    ap.add_argument("--fp_frac", type=float, default=0.72)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val_count", type=int, default=12)
    ap.add_argument("--use_all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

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
    bg_flag = torch.from_numpy((~fg_mask).astype(np.float32)).to(device)
    n_fg_tot, n_hit = len(fg_idx_t), len(hit_idx)

    model = SuperposHashedNeRF(
        superpos_mode=args.superpos_mode, alpha=args.alpha,
        arch="hashed", H=args.H, L=args.L, w0=args.w0, act="siren",
        render_head="neus", k_hid=args.k_hid, k_io=args.k_io,
        view_mode="none", hash_K=args.hash_K, hash_mode="standard", cam_gain=True,
    ).to(device)

    print(
        f"[{Path(args.save).stem}] dev={device} H={args.H} L={args.L} K={args.hash_K} "
        f"mode={args.superpos_mode} alpha={args.alpha} steps={args.steps} use_all={args.use_all}",
        flush=True,
    )

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)

    step_fp = int(args.steps * args.fp_frac)
    step_ste = int(args.steps * min(0.95, args.fp_frac + (1.0 - args.fp_frac) * 0.5))
    ema_start = int(step_fp * 0.5)
    ema_params: dict[str, torch.Tensor] | None = None
    synced = False
    best_fp = -1e9
    best_q = -1e9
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
            qm = "fp"
        else:
            if not synced:
                model.Ws[0].set_best_scale_mse()
                synced = True
            qm = "noise" if step < step_ste else "ste"

        rp, acc = T6.render_rays(model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx], N=64, jitter=True, qmode=qm)
        loss = F.mse_loss(rp, rgb_all[idx]) + args.bg_pen * ((acc * bg_flag[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if args.ema > 0 and step >= ema_start:
            if ema_params is None:
                ema_params = {k: v.detach().clone() for k, v in model.named_parameters()}
            else:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        ema_params[k].mul_(args.ema).add_(v.detach(), alpha=1.0 - args.ema)

        if step == step_fp or step == step_ste or step % args.eval_every == 0 or step == args.steps:
            pf = T6.eval_val(model, data, device, N=64, qmode="fp", ss2x2=False)
            pq = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
            ema_s = ""
            if ema_params is not None and step > step_fp:
                bak = {k: v.detach().clone() for k, v in model.named_parameters()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(ema_params[k])
                pe = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
                ema_s = f" ema={pe:.3f}"
                if pe > best_q:
                    best_q = pe
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(bak[k])
            if pq > best_q and step >= step_fp:
                best_q = pq
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_fp = max(best_fp, pf)
            bv = math.exp(min(model.log_beta.item(), math.log(90.0)))
            print(f"  step {step:5d}/{args.steps} [{qm:5s}] loss={loss.item():.5f} fp={pf:.3f} q={pq:.3f}{ema_s} beta={bv:.1f} ({time.time()-t0:.1f}s)", flush=True)

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ema_params is not None:
        for k, v in ema_params.items():
            final_ema_state[k] = v.detach().cpu().clone()

    sp = Path(args.save)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": best_state if best_state is not None else final_state,
        "final_state": final_state,
        "final_ema_state": final_ema_state,
        "args": vars(args).copy(),
        "best_q": best_q,
        "best_fp": best_fp,
    }, sp)
    print(f"SAVED {sp}: best_fp={best_fp:.3f} | best_q={best_q:.3f} dB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
