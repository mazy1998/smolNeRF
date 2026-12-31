#!/usr/bin/env python3
"""Round 4 Zero-Symmetry NeRF Architecture & Coding-Theory Workbench.

Tests genuinely new NeRF architectures AND Round 3 moonshots (ALL 100% zero symmetry!):
  Architectures (--arch):
    - shear_tied : Modular column shearing W_k = W[(i + k*j) % H, j] (0 extra weight bytes!)
    - phase_tied : Phase-indexed damped recurrence h = (1-a)h + a*sin(h@W + b + sin(z + k*phi))
    - hashed     : HashedNets virtual wide untied MLP from tiny weight bucket K
    - butterfly  : Butterfly 2-factor Kronecker-like layer (a x b reshape, H*(a+b) weights/stage)
    - split_surf : Tiny geometry sigma(x) net + 1x/pixel wider surface-only color net c(x*, d)
    - untied     : Standard L-layer untied MLP (clean ablation base for WIRE, NeuS, rANS, SS2x2)
  Activations (--act):
    - siren : sin(z)
    - gauss : Localized Gaussian exp(-z^2)
    - wire  : Localized real Gabor wavelet exp(-(a*z)^2) * sin(z)
  Render heads (--render_head):
    - density : Standard softplus(z0) * dt -> exp(-cumsum)
    - neus    : Signed Distance Field s(x) + learned sharpness beta -> NeuS alpha
  Extras:
    - --rate_lam  : Smooth Laplace code-length penalty driving sparse weights for rANS95!
    - --jitter_px : Sub-pixel ray jitter during training (+ --ss2x2 2x2 supersampled val eval!)

STRICTLY reads data/train_data.npz (NEVER reads data/tiny_nerf_data.npz).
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
TRAIN_PATH = ROOT / "data" / "train_data.npz"
sys.path.insert(0, str(ROOT / "experiments" / "hq_final"))

BMIN = np.array([-0.68, -1.20, -0.62], dtype=np.float32)
BMAX = np.array([ 0.68,  1.20,  1.06], dtype=np.float32)
CENTER = 49.5
CTR_NP = np.array([0.0, 0.0, 0.22], dtype=np.float32)
RAD_NP = np.array([0.68, 1.20, 0.84], dtype=np.float32)


def get_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_rays(use_all: bool = True, val_count: int = 6):
    d = np.load(TRAIN_PATH)
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    i, j = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dirs_cam = np.stack([(i - CENTER) / focal, -(j - CENTER) / focal, -np.ones_like(i)], -1).astype(np.float32)

    all_ro, all_rd, all_rgb, all_tn, all_tf, all_hit, all_fg, all_vid, all_ij = [], [], [], [], [], [], [], [], []
    ij_flat = np.stack([i.ravel(), j.ravel()], -1).astype(np.float32)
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
        all_ij.append(ij_flat)

    ro = np.concatenate(all_ro); rd = np.concatenate(all_rd); rgb = np.concatenate(all_rgb)
    tn = np.concatenate(all_tn); tf = np.concatenate(all_tf)
    hit = np.concatenate(all_hit); fg = np.concatenate(all_fg); vid = np.concatenate(all_vid)
    ij_all = np.concatenate(all_ij)

    n_views = len(imgs)
    va_views = list(range(n_views - val_count, n_views))
    tr_mask = np.ones(len(ro), dtype=bool) if use_all else ~np.isin(vid, va_views)

    return {
        "ro": ro[tr_mask], "rd": rd[tr_mask], "rgb": rgb[tr_mask],
        "tn": tn[tr_mask], "tf": tf[tr_mask], "hit": hit[tr_mask], "fg": fg[tr_mask],
        "vid": vid[tr_mask], "ij": ij_all[tr_mask],
        "poses": poses, "val_imgs": imgs[va_views], "val_poses": poses[va_views],
        "focal": focal, "dirs_cam": dirs_cam,
    }


def quantize_sym(w: torch.Tensor, levels: int, scale: torch.Tensor | float) -> torch.Tensor:
    s = scale if isinstance(scale, torch.Tensor) else torch.tensor(scale, device=w.device, dtype=w.dtype)
    s = s.clamp(min=0.05)
    u = (w / s).clamp(-1.0, 1.0)
    q = torch.round((u + 1.0) * ((levels - 1) * 0.5)).clamp(0.0, float(levels - 1))
    return (q / ((levels - 1) * 0.5) - 1.0) * s


class QWeight(nn.Module):
    def __init__(self, init: torch.Tensor, levels: int):
        super().__init__()
        self.w = nn.Parameter(init.clone())
        self.levels = levels
        self.register_buffer("scale", torch.tensor(float(init.abs().max().clamp(min=0.05).item() * 1.05), dtype=torch.float32))
        self.register_buffer("fixed_scale", torch.tensor(False))

    def set_best_scale_mse(self, percs=(98.5, 99.0, 99.5, 99.8, 99.9, 100.0)):
        with torch.no_grad():
            wa = self.w.detach().abs().cpu().numpy().ravel()
            best_s = float(max(wa.max(), 0.05) * 1.001)
            best_err = float("inf")
            for p in percs:
                s = float(np.percentile(wa, p)) if p < 100.0 else float(wa.max() * 1.001)
                s = max(s, 0.05)
                wq = quantize_sym(self.w.detach(), self.levels, s)
                err = float(((wq - self.w.detach()) ** 2).mean().item())
                if err < best_err:
                    best_err = err; best_s = s
            self.scale.fill_(best_s); self.fixed_scale.fill_(True)
            return best_s

    def get(self, qmode: str = "fp") -> torch.Tensor:
        if qmode == "fp" or self.levels <= 0:
            return self.w
        s = self.scale if self.fixed_scale.item() else self.w.abs().max().clamp(min=0.05) * 1.001
        if qmode == "hard":
            return quantize_sym(self.w, self.levels, s)
        if qmode == "noise":
            wc = self.w.clamp(-s, s)
            return wc + (torch.rand_like(wc) - 0.5) * (2.0 * s / (self.levels - 1))
        if qmode == "ste":
            wc = self.w.clamp(-s, s)
            wq = quantize_sym(wc, self.levels, s)
            return wc + (wq - wc).detach()
        raise ValueError(qmode)


def apply_act(z: torch.Tensor, act: str) -> torch.Tensor:
    if act == "siren":
        return torch.sin(z)
    if act == "gauss":
        # Localized Gaussian RBF: decays to 0 in empty space!
        return torch.exp(-(z * z).clamp(max=20.0))
    if act == "wire":
        # Real Gabor wavelet: localized * oscillatory! (scale 0.45 envelope keeps active lobes)
        return torch.exp(-(0.42 * z) ** 2) * torch.sin(z)
    raise ValueError(act)


def make_hash_idx_sign(n_virtual: int, K: int, seed: int = 1):
    """Deterministic multiplicative hash (matches compact NumPy runtime expression!)."""
    idx = (np.arange(n_virtual, dtype=np.int64) * 7919 + seed * 104729) % K
    sgn = np.where(((np.arange(n_virtual, dtype=np.int64) * 2654435761) >> 16) & 1, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(idx), torch.from_numpy(sgn)


def make_balanced_hash_idx_sign(L: int, H: int, K: int):
    """Balanced layer-partitioned deterministic hash (zero collision variance, exact NumPy match!)."""
    assert K % L == 0, f"hash_K={K} must be divisible by L={L} for balanced hashing"
    K_l = K // L
    n = H * H
    j = np.arange(n, dtype=np.int64)
    idxs, sgns = [], []
    for l in range(L):
        idxs.append(((j * 7919 + 104729 * (l + 1)) % n) % K_l + l * K_l)
        sgns.append(np.where(((j * 2654435761 + l * 40503) >> 16) & 1, 1.0, -1.0).astype(np.float32))
    return torch.from_numpy(np.concatenate(idxs)), torch.from_numpy(np.concatenate(sgns))


class R4NeRF(nn.Module):
    def __init__(
        self,
        arch: str,
        H: int,
        L: int,
        w0: float = 20.0,
        act: str = "siren",
        render_head: str = "density",
        k_hid: int = 49,
        k_io: int = 925,
        view_mode: str = "none",
        # Architecture-specific knobs
        hash_K: int = 1100,
        hash_mode: str = "standard",
        cam_gain: bool = False,
        bf_a: int = 6,
        bf_b: int = 6,
        phase_alpha: float = 0.75,
        phase_step: float = 2.4,
        # split_surf knobs
        H_col: int = 56,
        L_geom: int = 3,
        L_col: int = 2,
    ):
        super().__init__()
        self.arch = arch
        self.H = H
        self.L = L
        self.w0 = w0
        self.act = act
        self.render_head = render_head
        self.k_hid = k_hid
        self.k_io = k_io
        self.view_mode = view_mode
        self.hash_K = hash_K
        self.hash_mode = hash_mode
        self.cam_gain = cam_gain
        self.S = nn.Parameter(torch.tensor([0.03, -0.03, 0.08], dtype=torch.float32)) if cam_gain else None
        self.bf_a = bf_a
        self.bf_b = bf_b
        self.phase_alpha = phase_alpha
        self.phase_step = phase_step
        self.H_col = H_col
        self.L_geom = L_geom
        self.L_col = L_col

        self.register_buffer("ctr", torch.tensor(CTR_NP, dtype=torch.float32))
        self.register_buffer("rad", torch.tensor(RAD_NP, dtype=torch.float32))

        # Scale initial first-layer freq nicely for gauss/wire vs siren
        eff_w0 = w0 if act == "siren" else (min(w0, 8.0) if act == "gauss" else min(w0, 12.0))
        std0 = eff_w0 / math.sqrt(3.0) * 0.45
        std_h = math.sqrt(6.0 / H) if act == "siren" else math.sqrt(2.0 / H)

        self.A = QWeight(torch.randn(3, H) * std0, k_io)
        self.b0 = QWeight(torch.randn(H) * 0.5, k_io)

        # Build hidden parameters
        if arch in ("shear_tied", "phase_tied"):
            self.Ws = nn.ModuleList([QWeight((torch.rand(H, H) * 2 - 1) * std_h, k_hid)])
            self.bs = nn.ModuleList([QWeight(torch.zeros(H), 95)])
            if arch == "shear_tied":
                ii, jj = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
                perms = [torch.from_numpy(((ii + k * jj) % H) * H + jj).long().ravel() for k in range(L)]
                self.register_buffer("shear_perms", torch.stack(perms, 0))  # (L, H*H)
        elif arch == "hashed":
            # Virtual L untied HxH matrices (+ optional 3xH view matrix) drawn from ONE flat bucket of K weights!
            n_virt = L * H * H + (3 * H if view_mode == "hashed" else 0)
            self.Ws = nn.ModuleList([QWeight((torch.rand(hash_K) * 2 - 1) * std_h, k_hid)])
            self.bs = nn.ModuleList([QWeight(torch.zeros(H), 95) for _ in range(L)])
            if hash_mode == "balanced":
                assert view_mode != "hashed", "balanced hash supports view_mode in (none, full)"
                idx, sgn = make_balanced_hash_idx_sign(L, H, hash_K)
            else:
                idx, sgn = make_hash_idx_sign(n_virt, hash_K, seed=1)
            self.register_buffer("h_idx", idx)
            self.register_buffer("h_sgn", sgn)
        elif arch == "butterfly":
            assert bf_a * bf_b == H, f"{bf_a}*{bf_b} != {H}"
            # L stages alternating axis-A (bf_b mats of bf_a x bf_a) and axis-B (bf_a mats of bf_b x bf_b)
            mats = []
            for k in range(L):
                if k % 2 == 0:
                    s = math.sqrt(6.0 / bf_a)
                    mats.append(QWeight((torch.rand(bf_b, bf_a, bf_a) * 2 - 1) * s, k_hid))
                else:
                    s = math.sqrt(6.0 / bf_b)
                    mats.append(QWeight((torch.rand(bf_a, bf_b, bf_b) * 2 - 1) * s, k_hid))
            self.Ws = nn.ModuleList(mats)
            self.bs = nn.ModuleList([QWeight(torch.zeros(H), 95) for _ in range(L)])
        elif arch == "split_surf":
            # Tiny geometry tied/untied MLP (output: 1 scalar sigma) + wide surface-only color MLP (runs 1x/ray!)
            self.Ws = nn.ModuleList([QWeight((torch.rand(H, H) * 2 - 1) * std_h, k_hid) for _ in range(1)])
            self.bs = nn.ModuleList([QWeight(torch.zeros(H), 95)])
            self.Wsig = QWeight(torch.randn(H, 1) * (std_h * 0.5), k_io)
            self.bsig = QWeight(torch.tensor([-1.5]), k_io)
            # Surface color MLP: input [x*(3), view_dir(3)] -> H_col -> ... -> RGB(3)
            std_c0 = 10.0 / math.sqrt(6.0) * 0.45
            std_ch = math.sqrt(6.0 / H_col)
            self.Ac = QWeight(torch.randn(6, H_col) * std_c0, k_io)
            self.bc0 = QWeight(torch.randn(H_col) * 0.4, k_io)
            self.Wcs = nn.ModuleList([QWeight((torch.rand(H_col, H_col) * 2 - 1) * std_ch, k_hid) for _ in range(1)])
            self.bcs = nn.ModuleList([QWeight(torch.zeros(H_col), 95)])
            self.Wrgb = QWeight(torch.randn(H_col, 3) * (std_ch * 0.5), k_io)
            self.brgb = QWeight(torch.zeros(3), k_io)
        elif arch == "untied":
            self.Ws = nn.ModuleList([QWeight((torch.rand(H, H) * 2 - 1) * std_h, k_hid) for _ in range(L)])
            self.bs = nn.ModuleList([QWeight(torch.zeros(H), 95) for _ in range(L)])
        else:
            raise ValueError(arch)

        # View-dir for non-split nets
        if arch != "split_surf" and view_mode == "full":
            self.V = QWeight(torch.randn(3, H) * 0.15, k_io)
        else:
            self.V = None

        if arch != "split_surf":
            std_o = math.sqrt(6.0 / H) * 0.5
            self.Wout = QWeight(torch.randn(H, 4) * std_o, k_io)
            b0_sig = 0.5 if render_head == "neus" else -1.5
            self.bout = QWeight(torch.tensor([b0_sig, 0.0, 0.0, 0.0]), k_io)

        # NeuS single scalar sharpness log(beta), initialized softly at beta=6.0
        if render_head == "neus":
            self.log_beta = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))
        else:
            self.log_beta = None

    def hidden_params(self) -> list[QWeight]:
        lst = list(self.Ws)
        if self.arch == "split_surf":
            lst.extend(list(self.Wcs))
        return lst

    def forward_field(self, x_raw: torch.Tensor, v_dir: torch.Tensor | None, qmode: str = "fp"):
        """Evaluate (M, N, 4) field for standard architectures (non-split)."""
        x = (x_raw - self.ctr) / self.rad
        io_q = "hard" if qmode == "hard" else ("ste" if qmode == "ste" else "fp")
        A = self.A.get(io_q); b0 = self.b0.get(io_q)
        z0 = x @ A + b0
        g = apply_act(z0, self.act)
        h = g

        if self.arch == "shear_tied":
            W_flat = self.Ws[0].get(qmode).reshape(-1)
            bk = self.bs[0].get(io_q)
            for k in range(self.L):
                Wk = W_flat[self.shear_perms[k]].reshape(self.H, self.H)
                h = apply_act(h @ Wk + bk + g, self.act)
        elif self.arch == "phase_tied":
            W = self.Ws[0].get(qmode)
            bk = self.bs[0].get(io_q)
            a = self.phase_alpha
            for k in range(self.L):
                gk = apply_act(z0 + k * self.phase_step, self.act)
                hn = apply_act(h @ W + bk + gk, self.act)
                h = (1.0 - a) * h + a * hn
        elif self.arch == "hashed":
            tbl = self.Ws[0].get(qmode)
            flat = tbl[self.h_idx] * self.h_sgn
            n_w = self.L * self.H * self.H
            W_all = flat[:n_w].reshape(self.L, self.H, self.H)
            if self.view_mode == "hashed":
                V = flat[n_w:].reshape(3, self.H)
            else:
                V = self.V.get(io_q) if self.V is not None else None
            for k in range(self.L):
                pre = h @ W_all[k] + self.bs[k].get(io_q) + (g if k > 0 else 0.0)
                if V is not None and v_dir is not None and k == self.L - 1:
                    pre = pre + v_dir @ V
                h = apply_act(pre, self.act)
        elif self.arch == "butterfly":
            M_shape = h.shape[:-1]
            for k in range(self.L):
                Wk = self.Ws[k].get(qmode)
                bk = self.bs[k].get(io_q)
                if k % 2 == 0:
                    hb = h.reshape(*M_shape, self.bf_b, self.bf_a)
                    hy = torch.einsum("...ba,bac->...bc", hb, Wk).reshape(*M_shape, self.H)
                else:
                    hb = h.reshape(*M_shape, self.bf_b, self.bf_a)
                    hy = torch.einsum("...ba,abc->...ca", hb, Wk).reshape(*M_shape, self.H)
                h = apply_act(hy + bk + (g if k > 0 else 0.0), self.act)
        elif self.arch == "untied":
            V = self.V.get(io_q) if self.V is not None else None
            for k in range(self.L):
                pre = h @ self.Ws[k].get(qmode) + self.bs[k].get(io_q) + (g if k > 0 else 0.0)
                if V is not None and v_dir is not None and k == self.L - 1:
                    pre = pre + v_dir @ V
                h = apply_act(pre, self.act)

        return h @ self.Wout.get(io_q) + self.bout.get(io_q)

    def render_split(self, pts: torch.Tensor, rd: torch.Tensor, dt: torch.Tensor, t: torch.Tensor, qmode: str = "fp"):
        """Split Geometry (N samples/ray) + Wide Surface-Only Color Net (1 sample/ray!)."""
        io_q = "hard" if qmode == "hard" else ("ste" if qmode == "ste" else "fp")
        x = (pts - self.ctr) / self.rad
        g = h = apply_act(x @ self.A.get(io_q) + self.b0.get(io_q), self.act)
        W = self.Ws[0].get(qmode); b = self.bs[0].get(io_q)
        for _ in range(self.L_geom):
            h = apply_act(h @ W + b + g, self.act)
        z0 = (h @ self.Wsig.get(io_q) + self.bsig.get(io_q)).squeeze(-1)  # (M, N)
        s = F.softplus(z0) * dt[:, None]
        c = torch.cumsum(s, dim=-1)
        w = torch.exp(-(c - s)) * (1.0 - torch.exp(-s))  # (M, N)
        acc = w.sum(dim=1)  # (M,)
        # Expected surface point x* = sum(w_i * x_i) / max(acc, 1e-4)
        denom = acc.clamp(min=1e-4)[:, None]
        x_star = (w[:, :, None] * x).sum(dim=1) / denom  # (M, 3) normalized!
        vn = rd / torch.linalg.norm(rd, dim=-1, keepdim=True).clamp(min=1e-6)
        inp_c = torch.cat([x_star, vn], dim=-1)  # (M, 6)
        gc = hc = torch.sin(inp_c @ self.Ac.get(io_q) + self.bc0.get(io_q))
        Wc = self.Wcs[0].get(qmode); bc = self.bcs[0].get(io_q)
        for _ in range(self.L_col):
            hc = torch.sin(hc @ Wc + bc + gc)
        rgb_surf = torch.sigmoid(hc @ self.Wrgb.get(io_q) + self.brgb.get(io_q))
        return rgb_surf * acc[:, None], acc

    def est_payload(self) -> int:
        b_io = 1.5 if self.k_io == 925 else 2.0
        b_h = {95: 1.0, 49: 6/7, 38: 0.8, 30: 0.75, 20: 2/3}.get(self.k_hid, math.log2(self.k_hid) / math.log2(95))
        n_io = self.A.w.numel() + self.b0.w.numel()
        if self.arch == "split_surf":
            n_io += self.Wsig.w.numel() + self.bsig.w.numel() + self.Ac.w.numel() + self.bc0.w.numel() + self.Wrgb.w.numel() + self.brgb.w.numel()
            n_b95 = sum(b.w.numel() for b in self.bs) + sum(b.w.numel() for b in self.bcs)
        else:
            n_io += self.Wout.w.numel() + self.bout.w.numel()
            if self.V is not None:
                n_io += self.V.w.numel()
            n_b95 = sum(b.w.numel() for b in self.bs)
        n_h = sum(w.w.numel() for w in self.hidden_params())
        return int(math.ceil(n_io * b_io)) + n_b95 + int(math.ceil(n_h * b_h))


def render_rays(model: R4NeRF, ro, rd, tn, tf, N: int, jitter: bool, qmode: str, view_drop: float = 0.0, force_no_view: bool = False):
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

    if model.arch == "split_surf":
        return model.render_split(pts, rd, dt, t, qmode=qmode)

    v_dir = None
    if model.V is not None or (model.arch == "hashed" and model.view_mode == "hashed"):
        if force_no_view:
            v_dir = torch.zeros(M, N, 3, device=ro.device, dtype=ro.dtype)
        else:
            vn = rd / torch.linalg.norm(rd, dim=-1, keepdim=True).clamp(min=1e-6)
            v_dir = vn[:, None, :].expand(M, N, 3)
            if view_drop > 0.0:
                keep = (torch.rand(M, 1, 1, device=ro.device, dtype=ro.dtype) > view_drop).to(ro.dtype)
                v_dir = v_dir * keep

    out = model.forward_field(pts, v_dir, qmode=qmode)
    rgb_pts = torch.sigmoid(out[..., 1:])

    if model.render_head == "neus":
        # NeuS discrete CDF opacity from SDF s(x) = out[..., 0]
        beta = torch.exp(model.log_beta.clamp(max=math.log(90.0)))
        phi = torch.sigmoid(beta * out[..., 0])  # (M, N), positive outside -> negative inside
        phi_next = torch.cat([phi[:, 1:], torch.ones_like(phi[:, :1])], dim=-1)
        alpha = ((phi - phi_next) / (phi + 1e-5)).clamp(0.0, 1.0)
        # Wait: standard NeuS uses +SDF outside -> decreases going inward -> phi_i > phi_{i+1}!
        # On last sample, set phi_next=0? No, outside background is +SDF -> phi=1 -> if exiting box stays +SDF -> alpha=0!
        log_om = torch.log((1.0 - alpha).clamp(min=1e-6))
        c = torch.cumsum(log_om, dim=-1)
        w = torch.exp(c - log_om) * alpha
    else:
        s = F.softplus(out[..., 0]) * dt[:, None]
        c = torch.cumsum(s, dim=-1)
        w = torch.exp(-(c - s)) * (1.0 - torch.exp(-s))

    rgb = (w[..., None] * rgb_pts).sum(dim=1)
    if getattr(model, "S", None) is not None:
        rgb = rgb * F.relu(1.0 + (ro * model.S).sum(dim=-1, keepdim=True))
    acc = w.sum(dim=1)
    return rgb, acc


@torch.no_grad()
def eval_val(model: R4NeRF, data: dict, device: torch.device, N: int, qmode: str = "fp", ss2x2: bool = False) -> float:
    imgs = data["val_imgs"]
    poses = data["val_poses"]
    focal = data["focal"]
    i0, j0 = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    offsets = [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] if ss2x2 else [(0.0, 0.0)]
    psnrs = []
    for v in range(len(imgs)):
        c2w = poses[v]
        acc_img = np.zeros((10000, 3), dtype=np.float32)
        for ox, oy in offsets:
            dc = np.stack([(i0 + ox - CENTER) / focal, -(j0 + oy - CENTER) / focal, -np.ones_like(i0)], -1).astype(np.float32)
            rd = (dc @ c2w[:3, :3].T).reshape(-1, 3)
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
                    cr, _ = render_rays(model, ro_t[s:s+512], rd_t[s:s+512], tn_t[s:s+512], tf_t[s:s+512], N=N, jitter=False, qmode=qmode)
                    chunks.append(cr.cpu().numpy())
                pred[idx] = np.concatenate(chunks, 0)
            acc_img += np.clip(pred, 0, 1)
        acc_img /= len(offsets)
        mse = float(np.mean((acc_img.reshape(100, 100, 3) - imgs[v]) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["shear_tied", "phase_tied", "hashed", "butterfly", "split_surf", "untied"], required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--act", choices=["siren", "gauss", "wire"], default="siren")
    ap.add_argument("--render_head", choices=["density", "neus"], default="density")
    ap.add_argument("--view_mode", choices=["none", "full", "hashed"], default="none")
    ap.add_argument("--w0", type=float, default=20.0)
    ap.add_argument("--k_hid", type=int, default=49)
    ap.add_argument("--k_io", type=int, default=925, choices=[925, 9025])
    ap.add_argument("--hash_K", type=int, default=1100)
    ap.add_argument("--hash_mode", choices=["standard", "balanced"], default="standard")
    ap.add_argument("--cam_gain", action="store_true")
    ap.add_argument("--val_count", type=int, default=12)
    ap.add_argument("--sil_lam", type=float, default=0.0)
    ap.add_argument("--view_delay_frac", type=float, default=0.0)
    ap.add_argument("--view_drop", type=float, default=0.0)
    ap.add_argument("--bf_a", type=int, default=6)
    ap.add_argument("--bf_b", type=int, default=6)
    ap.add_argument("--phase_alpha", type=float, default=0.75)
    ap.add_argument("--phase_step", type=float, default=2.4)
    ap.add_argument("--H_col", type=int, default=56)
    ap.add_argument("--L_geom", type=int, default=3)
    ap.add_argument("--L_col", type=int, default=2)
    ap.add_argument("--rate_lam", type=float, default=0.0)
    ap.add_argument("--jitter_px", action="store_true")
    ap.add_argument("--ss2x2", action="store_true")
    ap.add_argument("--N_train", type=int, default=64)
    ap.add_argument("--N_render", type=int, default=64)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--bg_pen", type=float, default=1e-3)
    ap.add_argument("--fp_frac", type=float, default=0.72)
    ap.add_argument("--qat_mode", choices=["noise", "ste", "mixed"], default="mixed")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--use_all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = get_device()
    data = load_rays(use_all=args.use_all, val_count=args.val_count)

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
    fg_flag_all = torch.from_numpy(fg_mask.astype(np.float32)).to(device)
    n_hit = len(hit_idx)

    model = R4NeRF(
        arch=args.arch, H=args.H, L=args.L, w0=args.w0, act=args.act,
        render_head=args.render_head, k_hid=args.k_hid, k_io=args.k_io,
        view_mode=args.view_mode, hash_K=args.hash_K, hash_mode=args.hash_mode, cam_gain=args.cam_gain, bf_a=args.bf_a, bf_b=args.bf_b,
        phase_alpha=args.phase_alpha, phase_step=args.phase_step,
        H_col=args.H_col, L_geom=args.L_geom, L_col=args.L_col,
    ).to(device)

    pay = model.est_payload()
    print(f"[{Path(args.save).stem}] dev={device} arch={args.arch}({args.hash_mode}) H={args.H} L={args.L} head={args.render_head} view={args.view_mode} k_hid={args.k_hid} k_io={args.k_io} sil={args.sil_lam} vd={args.view_delay_frac}/{args.view_drop} val={args.val_count}", flush=True)
    print(f"  est payload: {pay} B (est total ~{pay+700} B)", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)
    ema_params = {k: v.detach().clone() for k, v in model.named_parameters()} if args.ema > 0 else None

    step_fp = int(args.steps * args.fp_frac)
    step_mid = int(args.steps * min(0.95, args.fp_frac + (1.0 - args.fp_frac) * 0.5))
    synced = False
    best_q = -1e9; best_fp = -1e9; best_state = None
    eval_every = args.eval_every if args.eval_every > 0 else max(1, args.steps // 6)
    t0 = time.time()

    # Optional sub-pixel jitter tensors on device
    if args.jitter_px:
        poses_t = torch.from_numpy(data["poses"]).to(device)
        vid_t = torch.from_numpy(data["vid"][hit_idx]).long().to(device)
        ij_t = torch.from_numpy(data["ij"][hit_idx]).to(device)
        focal = float(data["focal"])

    for step in range(1, args.steps + 1):
        fg_frac = max(0.0, 0.40 * (1.0 - step / (args.steps * 0.45)))
        n_fg = int(args.batch * fg_frac)
        if n_fg > 0:
            idx = torch.cat([fg_idx_t[torch.randint(0, n_fg_tot, (n_fg,), device=device)], torch.randint(0, n_hit, (args.batch - n_fg,), device=device)])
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

        ro_b, tn_b, tf_b = ro_all[idx], tn_all[idx], tf_all[idx]
        if args.jitter_px:
            ij_j = ij_t[idx] + (torch.rand(args.batch, 2, device=device) - 0.5)
            dc_j = torch.stack([(ij_j[:, 0] - CENTER) / focal, -(ij_j[:, 1] - CENTER) / focal, -torch.ones(args.batch, device=device)], -1)
            R_b = poses_t[vid_t[idx], :3, :3]
            rd_b = torch.bmm(dc_j[:, None, :], R_b.transpose(1, 2)).squeeze(1)
        else:
            rd_b = rd_all[idx]

        force_no_v = (args.view_delay_frac > 0.0 and step <= int(args.steps * args.view_delay_frac))
        vdrop_cur = 0.0 if force_no_v else args.view_drop
        rgb_p, acc = render_rays(model, ro_b, rd_b, tn_b, tf_b, N=args.N_train, jitter=True, qmode=qmode, view_drop=vdrop_cur, force_no_view=force_no_v)
        loss = F.mse_loss(rgb_p, rgb_all[idx])
        if args.bg_pen > 0:
            loss = loss + args.bg_pen * ((acc * bg_flag_all[idx]) ** 2).mean()
        if args.sil_lam > 0:
            loss = loss + args.sil_lam * (((1.0 - acc) * fg_flag_all[idx]) ** 2).mean()
        if args.rate_lam > 0:
            # Smooth Laplace L1 rate surrogate on hidden weights (drives zeros for rANS95!)
            rl = sum(wq.w.abs().mean() / wq.w.abs().max().clamp(min=0.1) for wq in model.hidden_params()) / len(model.hidden_params())
            loss = loss + args.rate_lam * rl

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

        if step == 1 or step == step_fp or step == step_mid or step % eval_every == 0 or step == args.steps:
            p_fp = eval_val(model, data, device, N=args.N_render, qmode="fp", ss2x2=False)
            p_q = eval_val(model, data, device, N=args.N_render, qmode="hard", ss2x2=False)
            p_ema = -1.0; use_ema = False
            if ema_params is not None and step > step_fp:
                bak = {k: v.detach().clone() for k, v in model.named_parameters()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(ema_params[k])
                p_ema = eval_val(model, data, device, N=args.N_render, qmode="hard", ss2x2=False)
                if p_ema > p_q:
                    use_ema = True
                else:
                    with torch.no_grad():
                        for k, v in model.named_parameters():
                            v.copy_(bak[k])
            cur_q = p_ema if use_ema else p_q
            if p_fp > best_fp: best_fp = p_fp
            if cur_q > best_q:
                best_q = cur_q
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            extra = f" ema={p_ema:.2f}" if p_ema > 0 else ""
            if model.log_beta is not None:
                extra += f" beta={math.exp(min(model.log_beta.item(), math.log(90))):.1f}"
            print(f"  step {step:5d}/{args.steps} [{qmode:5s}] loss={loss.item():.5f} fp={p_fp:.2f} q={p_q:.2f}{extra} ({time.time()-t0:.1f}s)", flush=True)
            if use_ema:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(bak[k])

    if args.ss2x2 and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        p_ss = eval_val(model, data, device, N=args.N_render, qmode="hard", ss2x2=True)
        print(f"  SS2x2 eval on best_q: {best_q:.3f} -> {p_ss:.3f} dB (delta {p_ss-best_q:+.3f})", flush=True)

    final_ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ema_params is not None:
        for k, v in ema_params.items():
            final_ema_state[k] = v.detach().cpu().clone()

    sp = Path(args.save); sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "final_ema_state": final_ema_state, "args": vars(args), "best_q": best_q, "best_fp": best_fp}, sp)
    print(f"SAVED {sp}: best_fp={best_fp:.3f} dB | best_q={best_q:.3f} dB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
