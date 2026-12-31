#!/usr/bin/env python3
"""Round 3 Zero-Symmetry Pure-NeRF trainer (MPS-fast, distillation-enabled, QAT).

Synthesizes Round 3 theory from Claude (w1:p18) & Codex (w1:p19):
- 100% zero-symmetry (sym="none") signed 3D coordinates (x, y, z)
- Architectures: tied, bias_tied, film_tied (per-iter diagonal gate + bias),
  block (with optional per-iter bias/film), untied
- Optional alternating transpose recurrence (--alt_wt: W, W.T, W, W.T — 0 extra bytes!)
- View-dir modes: none, rank1 ((h@v)*(d@s)), achrom (((h@V)*d).sum(-1)), full (last-layer)
- Dense 3D teacher distillation from train-only hq_u84_l3_io2.pt (0 extra inference bytes!)
- Exact MSE-optimal percentile clip sync + coherent noise / STE QAT (k_hid in {95, 49, 38, 30})
- Optional EMA (0.999) + exact export-matching validation selection

STRICTLY reads data/train_data.npz (NEVER reads data/tiny_nerf_data.npz).
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_PATH = ROOT / "data" / "train_data.npz"
sys.path.insert(0, str(ROOT / "experiments" / "hq_final"))

BMIN = np.array([-0.68, -1.20, -0.62], dtype=np.float32)
BMAX = np.array([ 0.68,  1.20,  1.06], dtype=np.float32)
CENTER = 49.5
CTR_NP = np.array([0.0, 0.0, 0.22], dtype=np.float32)
RAD_NP = np.array([0.68, 1.20, 0.84], dtype=np.float32)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_rays(use_all: bool = True, val_count: int = 6):
    d = np.load(TRAIN_PATH)
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])

    i, j = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dirs_cam = np.stack([(i - CENTER) / focal, -(j - CENTER) / focal, -np.ones_like(i)], -1).astype(np.float32)

    all_ro, all_rd, all_rgb, all_tn, all_tf, all_hit, all_fg, all_vid = [], [], [], [], [], [], [], []
    for v in range(len(imgs)):
        c2w = poses[v]
        rd = (dirs_cam @ c2w[:3, :3].T).reshape(-1, 3)
        ro = np.broadcast_to(c2w[:3, 3], rd.shape).copy()
        rgb = imgs[v].reshape(-1, 3)
        inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
        t1 = (BMIN - ro) * inv
        t2 = (BMAX - ro) * inv
        tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
        tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
        hit = tf > tn
        fg = (rgb.max(-1) > 0.02) & hit
        all_ro.append(ro); all_rd.append(rd); all_rgb.append(rgb)
        all_tn.append(tn); all_tf.append(tf); all_hit.append(hit); all_fg.append(fg)
        all_vid.append(np.full(len(rd), v, dtype=np.int32))

    ro = np.concatenate(all_ro); rd = np.concatenate(all_rd); rgb = np.concatenate(all_rgb)
    tn = np.concatenate(all_tn); tf = np.concatenate(all_tf)
    hit = np.concatenate(all_hit); fg = np.concatenate(all_fg); vid = np.concatenate(all_vid)

    n_views = len(imgs)
    va_views = list(range(n_views - val_count, n_views))
    tr_mask = np.ones(len(ro), dtype=bool) if use_all else ~np.isin(vid, va_views)

    return {
        "ro": ro[tr_mask], "rd": rd[tr_mask], "rgb": rgb[tr_mask],
        "tn": tn[tr_mask], "tf": tf[tr_mask], "hit": hit[tr_mask], "fg": fg[tr_mask],
        "val_imgs": imgs[va_views], "val_poses": poses[va_views], "focal": focal,
        "dirs_cam": dirs_cam,
    }


def quantize_tensor_sym(w: torch.Tensor, levels: int, scale: torch.Tensor | float, compand: float = 0.0) -> torch.Tensor:
    """Differentiable-free symmetric quantize-dequantize matching exact exporter math."""
    s = scale if isinstance(scale, torch.Tensor) else torch.tensor(scale, device=w.device, dtype=w.dtype)
    s = s.clamp(min=0.05)
    u = (w / s).clamp(-1.0, 1.0)
    if compand > 0.0:
        # Invert f(t) = t * (1 - c + c * t^2) via 5 Newton steps
        t = u.clone()
        for _ in range(5):
            ft = t * (1.0 - compand + compand * t * t) - u
            df = (1.0 - compand + 3.0 * compand * t * t).clamp(min=0.05)
            t = (t - ft / df).clamp(-1.0, 1.0)
        q = torch.round((t + 1.0) * ((levels - 1) * 0.5)).clamp(0.0, float(levels - 1))
        tq = q / ((levels - 1) * 0.5) - 1.0
        return s * tq * (1.0 - compand + compand * tq * tq)
    q = torch.round((u + 1.0) * ((levels - 1) * 0.5)).clamp(0.0, float(levels - 1))
    return (q / ((levels - 1) * 0.5) - 1.0) * s


class QWeight(nn.Module):
    """Stores a weight tensor with LSQ/percentile-initialized clip scale & coherent noise QAT."""
    def __init__(self, init: torch.Tensor, levels: int, compand: float = 0.0):
        super().__init__()
        self.w = nn.Parameter(init.clone())
        self.levels = levels
        self.compand = compand
        s0 = float(init.abs().max().clamp(min=0.05).item() * 1.05)
        self.register_buffer("scale", torch.tensor(s0, dtype=torch.float32))
        self.register_buffer("fixed_scale", torch.tensor(False))

    def set_best_scale_mse(self, percs=(98.5, 99.0, 99.5, 99.8, 99.9, 100.0)):
        with torch.no_grad():
            wa = self.w.detach().abs().cpu().numpy().ravel()
            best_s = float(max(wa.max(), 0.05) * 1.001)
            best_err = float("inf")
            for p in percs:
                s = float(np.percentile(wa, p)) if p < 100.0 else float(wa.max() * 1.001)
                s = max(s, 0.05)
                wq = quantize_tensor_sym(self.w.detach(), self.levels, s, self.compand)
                err = float(((wq - self.w.detach()) ** 2).mean().item())
                if err < best_err:
                    best_err = err
                    best_s = s
            self.scale.fill_(best_s)
            self.fixed_scale.fill_(True)
            return best_s

    def get(self, qmode: str = "fp") -> torch.Tensor:
        if qmode == "fp" or self.levels <= 0:
            return self.w
        if self.fixed_scale.item():
            s = self.scale
        else:
            s = self.w.abs().max().clamp(min=0.05) * 1.001
        if qmode == "hard":
            return quantize_tensor_sym(self.w, self.levels, s, self.compand)
        if qmode == "noise":
            w_c = self.w.clamp(-s, s)
            delta = 2.0 * s / (self.levels - 1)
            return w_c + (torch.rand_like(w_c) - 0.5) * delta
        if qmode == "ste":
            w_c = self.w.clamp(-s, s)
            wq = quantize_tensor_sym(w_c, self.levels, s, self.compand)
            return w_c + (wq - w_c).detach()
        raise ValueError(qmode)


class R3PureNeRF(nn.Module):
    """100% zero-symmetry pure coordinate-MLP SIREN NeRF."""
    def __init__(
        self,
        arch: str,
        H: int,
        L: int,
        w0: float = 20.0,
        k_hid: int = 95,
        k_io: int = 925,
        compand: float = 0.0,
        n_blocks: int = 2,
        n_iters: int = 3,
        alt_wt: bool = False,
        view_mode: str = "none",  # none, rank1, achrom, full
        gb95: bool = False,
    ):
        super().__init__()
        self.arch = arch
        self.H = H
        self.L = L
        self.w0 = w0
        self.k_hid = k_hid
        self.k_io = k_io
        self.compand = compand
        self.n_blocks = n_blocks
        self.n_iters = n_iters
        self.alt_wt = alt_wt
        self.view_mode = view_mode

        # Input layer (normalized world coords (x-ct)/rd -> folded into A, b0 at export!)
        std0 = w0 / math.sqrt(3.0) * 0.45
        self.A = QWeight(torch.randn(3, H) * std0, k_io, 0.0)
        self.b0 = QWeight(torch.randn(H) * 0.5, k_io, 0.0)

        # Determine number of hidden matrices, biases, and diagonal gates
        std_h = math.sqrt(6.0 / H)
        if arch == "tied":
            n_mats, n_b, n_s = 1, 1, 0
            self.depth = L
        elif arch == "bias_tied":
            n_mats, n_b, n_s = 1, L, 0
            self.depth = L
        elif arch == "film_tied":
            n_mats, n_b, n_s = 1, L, L
            self.depth = L
        elif arch == "block":
            n_mats, n_b, n_s = n_blocks, n_blocks, 0
            self.depth = n_blocks * n_iters
        elif arch == "block_bias":
            n_mats, n_b, n_s = n_blocks, n_blocks * n_iters, 0
            self.depth = n_blocks * n_iters
        elif arch == "block_film":
            n_mats, n_b, n_s = n_blocks, n_blocks * n_iters, n_blocks * n_iters
            self.depth = n_blocks * n_iters
        elif arch == "untied":
            n_mats, n_b, n_s = L, L, 0
            self.depth = L
        else:
            raise ValueError(arch)

        self.n_mats = n_mats
        self.n_b = n_b
        self.n_s = n_s

        self.Ws = nn.ModuleList([
            QWeight((torch.rand(H, H) * 2 - 1) * std_h, k_hid, compand)
            for _ in range(n_mats)
        ])
        b_lvl = 95 if gb95 else (k_io if n_s > 0 or arch in ("bias_tied", "block_bias") else 95)
        self.bs = nn.ModuleList([QWeight(torch.zeros(H), b_lvl, 0.0) for _ in range(n_b)])
        # Diagonal gates: stored as direct multiplicative gate s_k initialized near 1.0
        g_lvl = 95 if gb95 else k_io
        self.gs = nn.ModuleList([
            QWeight(torch.ones(H) + torch.randn(H) * 0.02, g_lvl, 0.0)
            for _ in range(n_s)
        ])

        # View-direction head options
        if view_mode == "full":
            self.V = QWeight(torch.randn(3, H) * 0.15, k_io, 0.0)
            self.vs = None
        elif view_mode == "achrom":
            self.V = QWeight(torch.randn(H, 3) * 0.12, k_io, 0.0)
            self.vs = None
        elif view_mode == "rank1":
            self.V = QWeight(torch.randn(H) * 0.12, k_io, 0.0)
            self.vs = QWeight(torch.randn(3) * 0.12, k_io, 0.0)
        elif view_mode == "none":
            self.V = None
            self.vs = None
        else:
            raise ValueError(view_mode)

        std_o = math.sqrt(6.0 / H) * 0.5
        self.Wout = QWeight(torch.randn(H, 4) * std_o, k_io, 0.0)
        self.bout = QWeight(torch.tensor([-1.5, 0.0, 0.0, 0.0]), k_io, 0.0)

        self.register_buffer("ctr", torch.tensor(CTR_NP, dtype=torch.float32))
        self.register_buffer("rad", torch.tensor(RAD_NP, dtype=torch.float32))

    def get_W_list(self, qmode: str):
        # Sample ONE coherent noise tensor per matrix across all recurrent iterations!
        return [w.get(qmode) for w in self.Ws]

    def get_b_list(self, qmode: str):
        # Keep IO-precision biases accurately quantized in hard/ste mode
        return [b.get("hard" if qmode == "hard" else ("ste" if qmode == "ste" else "fp")) for b in self.bs]

    def get_g_list(self, qmode: str):
        return [g.get("hard" if qmode == "hard" else ("ste" if qmode == "ste" else "fp")) for g in self.gs]

    def forward_pts(self, x_raw: torch.Tensor, v_dir: torch.Tensor | None = None, qmode: str = "fp"):
        x = (x_raw - self.ctr) / self.rad
        io_q = "hard" if qmode == "hard" else ("ste" if qmode == "ste" else "fp")
        A = self.A.get(io_q)
        b0 = self.b0.get(io_q)
        h = g = torch.sin(x @ A + b0)

        Ws = self.get_W_list(qmode)
        bs = self.get_b_list(qmode)
        gs = self.get_g_list(qmode)

        V = self.V.get(io_q) if self.V is not None else None
        vs = self.vs.get(io_q) if self.vs is not None else None

        for k in range(self.depth):
            if self.arch in ("tied", "bias_tied", "film_tied"):
                Wm = Ws[0].T if (self.alt_wt and (k & 1)) else Ws[0]
                bk = bs[0] if self.arch == "tied" else bs[k]
                sk = gs[k] if self.arch == "film_tied" else None
            elif self.arch in ("block", "block_bias", "block_film"):
                bi = k // self.n_iters
                Wm = Ws[bi].T if (self.alt_wt and (k & 1)) else Ws[bi]
                bk = bs[bi] if self.arch == "block" else bs[k]
                sk = gs[k] if self.arch == "block_film" else None
            else:  # untied
                Wm = Ws[k]
                bk = bs[k]
                sk = None

            inp = h * sk if sk is not None else h
            skip = 0.0 if (self.arch == "untied" and k == 0) else g
            pre = inp @ Wm + bk + skip
            if self.view_mode == "full" and v_dir is not None and k == self.depth - 1:
                pre = pre + v_dir @ V
            h = torch.sin(pre)

        out = h @ self.Wout.get(io_q) + self.bout.get(io_q)
        if v_dir is not None:
            if self.view_mode == "achrom":
                d_corr = ((h @ V) * v_dir).sum(dim=-1, keepdim=True)
                out = torch.cat([out[..., :1], out[..., 1:] + d_corr], dim=-1)
            elif self.view_mode == "rank1":
                d_corr = (h @ V).unsqueeze(-1) * (v_dir @ vs).unsqueeze(-1)
                out = torch.cat([out[..., :1], out[..., 1:] + d_corr], dim=-1)
        return out

    def est_bytes(self) -> tuple[int, int, int]:
        """Estimate payload bytes (io_b, b_b, h_b) assuming io_mode=k_io, b=95/k_io, hid=k_hid."""
        b_per_io = 1.5 if self.k_io == 925 else 2.0
        b_per_h = {95: 1.0, 49: 6/7, 38: 0.8, 30: 0.75, 20: 2/3}[self.k_hid]
        n_io = self.A.w.numel() + self.Wout.w.numel() + self.bout.w.numel()
        if self.V is not None:
            n_io += self.V.w.numel()
        if self.vs is not None:
            n_io += self.vs.w.numel()
        n_io += sum(g.w.numel() for g in self.gs if g.levels == self.k_io)
        n_b_io = sum(b.w.numel() for b in self.bs if b.levels == self.k_io)
        n_b_95 = sum(g.w.numel() for g in self.gs if g.levels != self.k_io) + sum(b.w.numel() for b in self.bs if b.levels != self.k_io)
        if self.b0.levels == self.k_io:
            n_io += self.b0.w.numel()
        else:
            n_b_95 += self.b0.w.numel()
        n_io += n_b_io
        n_h = sum(w.w.numel() for w in self.Ws)
        io_b = int(math.ceil(n_io * b_per_io))
        b_b = n_b_95
        h_b = int(math.ceil(n_h * b_per_h))
        return io_b, b_b, h_b


def load_teacher(ckpt_path: str, device: torch.device):
    import train_hq as TH
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    t = TH.SmolHQNeRF(
        arch=a["arch"], H=a["H"], L=a["L"], sym=a["sym"], use_view=a.get("use_view", False),
        w0=a["w0"], k_io=95, k_hid=95, n_blocks=a.get("n_blocks", 2), n_iters_per_block=a.get("n_iters", 2),
    ).to(device)
    t.load_state_dict(ck["state"])
    t.eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def render_rays(model: R3PureNeRF, ro, rd, tn, tf, N: int, jitter: bool, qmode: str, return_raw: bool = False):
    M = ro.shape[0]
    if jitter:
        edges = torch.linspace(0.0, 1.0, N + 1, device=ro.device, dtype=ro.dtype)
        u = edges[:-1] + torch.rand(M, N, device=ro.device, dtype=ro.dtype) * (1.0 / N)
        t = tn[:, None] + u * (tf - tn)[:, None]
    else:
        u = (torch.arange(N, device=ro.device, dtype=ro.dtype) + 0.5) / N
        t = tn[:, None] + u[None, :] * (tf - tn)[:, None]

    dt = ((tf - tn) / N) * torch.linalg.norm(rd, dim=-1)
    pts = ro[:, None, :] + rd[:, None, :] * t[:, :, None]

    v_dir = None
    if model.view_mode != "none":
        vn = rd / torch.linalg.norm(rd, dim=-1, keepdim=True).clamp(min=1e-6)
        v_dir = vn[:, None, :].expand(M, N, 3)

    out = model.forward_pts(pts, v_dir, qmode=qmode)
    sig = F.softplus(out[..., 0])
    s = sig * dt[:, None]
    rgb_pts = torch.sigmoid(out[..., 1:])
    c = torch.cumsum(s, dim=-1)
    w = torch.exp(-(c - s)) * (1.0 - torch.exp(-s))
    rgb = (w[..., None] * rgb_pts).sum(dim=1)
    acc = w.sum(dim=1)
    if return_raw:
        return rgb, acc, pts, v_dir, w, sig, rgb_pts
    return rgb, acc


@torch.no_grad()
def eval_val(model: R3PureNeRF, data: dict, device: torch.device, N: int, qmode: str = "fp") -> float:
    imgs = data["val_imgs"]
    poses = data["val_poses"]
    dirs_cam = data["dirs_cam"]
    psnrs = []
    for v in range(len(imgs)):
        c2w = poses[v]
        rd = (dirs_cam @ c2w[:3, :3].T).reshape(-1, 3)
        ro = np.broadcast_to(c2w[:3, 3], rd.shape).copy()
        inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
        t1 = (BMIN - ro) * inv; t2 = (BMAX - ro) * inv
        tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
        tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
        hit = tf > tn
        pred = np.zeros((10000, 3), dtype=np.float32)
        idx = np.where(hit)[0]
        if len(idx) > 0:
            ro_t = torch.from_numpy(ro[idx]).to(device)
            rd_t = torch.from_numpy(rd[idx]).to(device)
            tn_t = torch.from_numpy(tn[idx]).to(device)
            tf_t = torch.from_numpy(tf[idx]).to(device)
            chunks = []
            for s in range(0, len(idx), 512):
                c_rgb, _ = render_rays(model, ro_t[s:s+512], rd_t[s:s+512], tn_t[s:s+512], tf_t[s:s+512], N=N, jitter=False, qmode=qmode)
                chunks.append(c_rgb.cpu().numpy())
            pred[idx] = np.concatenate(chunks, 0)
        mse = float(np.mean((np.clip(pred.reshape(100, 100, 3), 0, 1) - imgs[v]) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["tied", "bias_tied", "film_tied", "block", "block_bias", "block_film", "untied"], required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--n_blocks", type=int, default=2)
    ap.add_argument("--n_iters", type=int, default=3)
    ap.add_argument("--alt_wt", action="store_true")
    ap.add_argument("--gb95", action="store_true")
    ap.add_argument("--view_mode", choices=["none", "rank1", "achrom", "full"], default="none")
    ap.add_argument("--w0", type=float, default=20.0)
    ap.add_argument("--k_hid", type=int, default=95, choices=[95, 49, 38, 30, 20])
    ap.add_argument("--k_io", type=int, default=925, choices=[925, 9025])
    ap.add_argument("--compand", type=float, default=0.0)
    ap.add_argument("--N_train", type=int, default=64)
    ap.add_argument("--N_render", type=int, default=64)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--bg_pen", type=float, default=1e-3)
    ap.add_argument("--fp_frac", type=float, default=0.65)
    ap.add_argument("--qat_mode", choices=["noise", "ste", "mixed"], default="mixed")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--teacher", type=str, default="")
    ap.add_argument("--distill_w", type=float, default=0.0)
    ap.add_argument("--distill_pts_w", type=float, default=0.0)
    ap.add_argument("--use_all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--save", type=str, required=True)
    ap.add_argument("--eval_every", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    data = load_rays(use_all=args.use_all, val_count=6)

    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    rgb_all = torch.from_numpy(data["rgb"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    fg_mask = data["fg"][hit_idx]
    fg_idx_t = torch.from_numpy(np.where(fg_mask)[0]).to(device)
    n_fg_tot = len(fg_idx_t)
    bg_flag_all = torch.from_numpy((~fg_mask).astype(np.float32)).to(device)
    n_hit = len(hit_idx)

    model = R3PureNeRF(
        arch=args.arch, H=args.H, L=args.L, w0=args.w0,
        k_hid=args.k_hid, k_io=args.k_io, compand=args.compand,
        n_blocks=args.n_blocks, n_iters=args.n_iters, alt_wt=args.alt_wt,
        view_mode=args.view_mode, gb95=args.gb95,
    ).to(device)

    teacher = load_teacher(args.teacher, device) if (args.teacher and (args.distill_w > 0 or args.distill_pts_w > 0)) else None

    io_b, b_b, h_b = model.est_bytes()
    tot_pay = io_b + b_b + h_b
    print(f"[{Path(args.save).stem}] dev={device} arch={args.arch} H={args.H} L={args.L} alt={args.alt_wt} view={args.view_mode} k_hid={args.k_hid} k_io={args.k_io} c={args.compand} distill={teacher is not None}", flush=True)
    print(f"  est payload: io={io_b} B + b={b_b} B + hid={h_b} B = {tot_pay} B (est total ~{tot_pay+550} B)", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)

    ema_params = {k: v.detach().clone() for k, v in model.named_parameters()} if args.ema > 0 else None
    step_fp = int(args.steps * args.fp_frac)
    step_mid = int(args.steps * min(0.95, args.fp_frac + (1.0 - args.fp_frac) * 0.5))
    synced = False

    best_q = -1e9
    best_fp = -1e9
    best_state = None
    eval_every = args.eval_every if args.eval_every > 0 else max(1, args.steps // 8)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        fg_frac = max(0.0, 0.40 * (1.0 - step / (args.steps * 0.45)))
        n_fg = int(args.batch * fg_frac)
        n_uni = args.batch - n_fg
        if n_fg > 0:
            idx = torch.cat([
                fg_idx_t[torch.randint(0, n_fg_tot, (n_fg,), device=device)],
                torch.randint(0, n_hit, (n_uni,), device=device),
            ])
        else:
            idx = torch.randint(0, n_hit, (args.batch,), device=device)

        if step <= step_fp:
            qmode = "fp"
        else:
            if not synced:
                # Percentile MSE-optimal clip sync once at QAT start!
                for wq in model.Ws:
                    wq.set_best_scale_mse()
                synced = True
            if args.qat_mode == "mixed":
                qmode = "noise" if step <= step_mid else "ste"
            else:
                qmode = args.qat_mode

        ro_b, rd_b, tn_b, tf_b = ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx]
        if teacher is not None:
            rgb_pred, acc, pts, v_dir_s, w_s, sig_s, col_s = render_rays(
                model, ro_b, rd_b, tn_b, tf_b, N=args.N_train, jitter=True, qmode=qmode, return_raw=True
            )
            with torch.no_grad():
                vn = rd_b / torch.linalg.norm(rd_b, dim=-1, keepdim=True).clamp(min=1e-6)
                vd_t = vn[:, None, :].expand(args.batch, args.N_train, 3)
                out_t = teacher.forward_pts(pts, vd_t, qmode="fp")
                sig_t = F.softplus(out_t[..., 0])
                col_t = torch.sigmoid(out_t[..., 1:])
                dt = ((tf_b - tn_b) / args.N_train) * torch.linalg.norm(rd_b, dim=-1)
                st = sig_t * dt[:, None]
                ct = torch.cumsum(st, dim=-1)
                wt = torch.exp(-(ct - st)) * (1.0 - torch.exp(-st))
                rgb_t = (wt[..., None] * col_t).sum(dim=1)
            loss = F.mse_loss(rgb_pred, rgb_all[idx])
            if args.distill_w > 0:
                loss = loss + args.distill_w * F.mse_loss(rgb_pred, rgb_t)
            if args.distill_pts_w > 0:
                # Dense 3D density + opacity-weighted color supervision
                l_sig = F.mse_loss(torch.log1p(sig_s), torch.log1p(sig_t))
                l_col = ((wt[..., None] + 0.02) * (col_s - col_t) ** 2).mean()
                loss = loss + args.distill_pts_w * (0.25 * l_sig + l_col)
        else:
            rgb_pred, acc = render_rays(
                model, ro_b, rd_b, tn_b, tf_b, N=args.N_train, jitter=True, qmode=qmode
            )
            loss = F.mse_loss(rgb_pred, rgb_all[idx])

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
                d_ema = args.ema
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        ema_params[k].mul_(d_ema).add_(v.detach(), alpha=1.0 - d_ema)

        if step == 1 or step == step_fp or step == step_mid or step % eval_every == 0 or step == args.steps:
            p_fp = eval_val(model, data, device, N=args.N_render, qmode="fp")
            p_q = eval_val(model, data, device, N=args.N_render, qmode="hard")
            p_ema_q = -1.0
            use_ema = False
            if ema_params is not None and step > step_fp:
                bak = {k: v.detach().clone() for k, v in model.named_parameters()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(ema_params[k])
                p_ema_q = eval_val(model, data, device, N=args.N_render, qmode="hard")
                if p_ema_q > p_q:
                    use_ema = True
                else:
                    with torch.no_grad():
                        for k, v in model.named_parameters():
                            v.copy_(bak[k])
            cur_q = p_ema_q if use_ema else p_q
            tag_e = f" ema={p_ema_q:.2f}" if p_ema_q > 0 else ""
            print(f"  step {step:5d}/{args.steps} [{qmode:5s}] loss={loss.item():.5f} fp={p_fp:.2f} q={p_q:.2f}{tag_e} ({time.time()-t0:.1f}s)", flush=True)
            if p_fp > best_fp:
                best_fp = p_fp
            if cur_q > best_q:
                best_q = cur_q
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if use_ema:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(bak[k])

    assert best_state is not None
    # Save best quantized-selected state (with exact scale buffers!)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "args": vars(args), "best_q": best_q, "best_fp": best_fp}, save_path)
    print(f"SAVED {save_path}: best_fp={best_fp:.3f} dB | best_q={best_q:.3f} dB | elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
