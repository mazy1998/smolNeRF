#!/usr/bin/env python3
"""Next-gen lean tiny-NeRF trainer with:
- Tight ray bounds [2.8, 5.4], unnormalized OpenGL dirs
- Exact X-mirror symmetry |x| (and soft/none options)
- Global directional sun shading: rgb *= (1 + (ro/4.03) @ s)
- Deep/narrow, residual, recurrent/shared-weight, low-rank, and RFF-SIREN architectures
- Straight-through QAT (uniform, Lloyd-ish / companded, mixed-precision, and 1-to-M hash-VQ)
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BBOX_CTR = np.array([0.0, 0.0, 0.23], dtype=np.float32)
BBOX_RAD = np.array([0.65, 1.12, 0.78], dtype=np.float32)
CAM_R = 4.0311284


def load_data(val_split=10, use_all=False):
    d = np.load("data/train_data.npz")
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    if use_all:
        return imgs, poses, imgs[-val_split:], poses[-val_split:], focal
    return imgs[:-val_split], poses[:-val_split], imgs[-val_split:], poses[-val_split:], focal


def make_ray_dirs(focal, H=100, W=100):
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    return np.stack([(i - 50) / focal, -(j - 50) / focal, -np.ones_like(i)], -1).astype(np.float32)


def precompute_rays(poses, focal, device):
    dirs = torch.from_numpy(make_ray_dirs(focal)).to(device)
    poses_t = torch.from_numpy(poses).to(device)
    R = poses_t[:, :3, :3]
    ro = poses_t[:, :3, 3]
    rd = torch.einsum("ijc,vkc->vijk", dirs, R)
    return ro, rd


def ste_quant_uniform(w, levels):
    """Symmetric/centered uniform STE quantization with detached range or soft max."""
    if levels <= 0:
        return w
    # Scale to cover max abs (slightly clipped at 99.5% or exact max)
    with torch.no_grad():
        s = w.abs().max().clamp(min=1e-6)
    if levels % 2 == 1:
        # e.g. 3 -> {-1, 0, 1}, 9 -> {-4..4}/4
        half = (levels - 1) // 2
        q = torch.round((w / s) * half).clamp(-half, half) / half * s
    else:
        # e.g. 4 -> {-1.5, -0.5, 0.5, 1.5}/1.5
        q = (torch.round((w / s) * (levels - 1) / 2 - 0.5) + 0.5) / ((levels - 1) / 2) * s
        q = q.clamp(-s, s)
    return w + (q - w).detach()


def ste_quant_uniform_s(w, s, levels):
    """Uniform STE quantization with LEARNABLE scale s > 0."""
    if levels <= 0:
        return w
    s_pos = s.abs().clamp(min=1e-5)
    half = (levels - 1) / 2.0
    if levels % 2 == 1:
        q = torch.round(w / s_pos * half).clamp(-half, half) / half * s_pos
    else:
        q = (torch.round(w / s_pos * half - 0.5) + 0.5).clamp(-half, half) / half * s_pos
    return w + (q - w).detach()


def ste_quant_learned_std(w, levels, clip_sig=2.8):
    """Uniform quantization with range = clip_sig * std(w)."""
    if levels <= 0:
        return w
    with torch.no_grad():
        s = (w.std() * clip_sig).clamp(min=1e-5)
    half = (levels - 1) / 2.0
    if levels % 2 == 1:
        q = torch.round(w / s * half).clamp(-half, half) / half * s
    else:
        q = (torch.round(w / s * half - 0.5) + 0.5).clamp(-half, half) / half * s
    return w + (q - w).detach()


class HashCodebook:
    """1-byte -> M-weight deterministic codebook on printable ASCII 35..126 (92) or 32..126 (95)."""
    @staticmethod
    def build(M, kind="sinsin", base=95, start=32, device="cpu"):
        b = np.arange(start, start + base, dtype=np.float64)[:, None]
        k = np.arange(1, M + 1, dtype=np.float64)[None, :]
        if kind == "sinsin":
            E = np.sin(b * (k ** 1.7)) + np.sin(b * (k * 2.3 + 1.0))
        elif kind == "sinpow":
            E = np.sin(b ** k)
        elif kind == "sinmul":
            E = np.sin(b * k)
        elif kind == "cosquad":
            E = np.cos(b * (k ** 1.5))
        elif kind == "sincos":
            E = np.sin(b * k * 1.7) + np.cos(b * k * 2.9)
        else:
            raise ValueError(kind)
        E = E / (E.std() + 1e-12)
        return torch.from_numpy(E.astype(np.float32)).to(device)


def ste_vq(w, E):
    """Quantize flattened w (padded to multiple of M) using codebook E (C, M) with optimal scale."""
    C, M = E.shape
    orig_shape = w.shape
    flat = w.reshape(-1)
    n = flat.numel()
    pad = (M - (n % M)) % M
    if pad:
        flat_p = F.pad(flat, (0, pad))
    else:
        flat_p = flat
    G = flat_p.view(-1, M)  # (P, M)
    with torch.no_grad():
        s = (G.std()).clamp(min=1e-5)
        Gn = G / s
        # nearest neighbor
        d = torch.cdist(Gn, E)  # (P, C)
        idx = d.argmin(-1)
        Gq = E[idx] * s
        # refine single scalar s
        denom = (Gq * Gq).sum().clamp(min=1e-12)
        s_opt = (G * Gq).sum() / denom
        Gq = Gq * s_opt
    flat_q = Gq.reshape(-1)[:n].reshape(orig_shape)
    return w + (flat_q - w).detach()


def make_rff_matrix(in_dim, k, scale, kind="det_gold"):
    i = np.arange(k, dtype=np.float32)
    if kind == "det_gold":
        z = 1.0 - 2.0 * (i + 0.5) / k
        r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        th = 2.39996323 * i
        dirs = np.stack([r * np.cos(th), r * np.sin(th), z], 0)
        if in_dim > 3:
            dirs = np.concatenate([dirs, (np.sin(i * 7.1) * 0.5)[None]], 0)
        m = (i + 1.0) / k
        B = dirs * (scale * (0.5 + 1.5 * m))
    elif kind == "det_sin":
        idx = np.arange(in_dim * k, dtype=np.float32)
        B = np.sin(idx.reshape(in_dim, k) * 1.6180339 + 0.5) * scale
    elif kind == "axis_pe":
        L = k // in_dim
        freqs = (2.0 ** np.arange(L, dtype=np.float32)) * (math.pi * 0.5 * scale)
        B = np.zeros((in_dim, in_dim * L), dtype=np.float32)
        for d in range(in_dim):
            for l in range(L):
                B[d, l * in_dim + d] = freqs[l]
    else:
        raise ValueError(kind)
    return torch.from_numpy(B.astype(np.float32))


class TinyNeRFv2(nn.Module):
    def __init__(self, arch="mlp", H=12, L=3, R=6, K=8, w0=3.0, w0_learn=False,
                 rff_kind="det_gold", rff_scale=2.5, act="sin",
                 sigma_act="softplus", color_act="clip_in",
                 sym="abs", sun="none", norm="tight",
                 use_bias=True, bias_out=True, fold_w0=False):
        super().__init__()
        self.arch = arch
        self.H = H
        self.L = L
        self.R = R
        self.K = K
        self.act_name = act
        self.sigma_act = sigma_act
        self.color_act = color_act
        self.sym = sym
        self.sun = sun
        self.norm = norm
        self.in_dim = 4 if sym == "soft" else 3
        self.use_bias = use_bias
        self.bias_out = bias_out

        if w0_learn:
            self.w0 = nn.Parameter(torch.tensor(float(w0)))
        else:
            self.register_buffer("w0", torch.tensor(float(w0)))

        # Build weights explicitly for clean QAT + export
        if arch == "mlp":
            dims = [self.in_dim] + [H] * L + [4]
            self.ws = nn.ParameterList([nn.Parameter(torch.empty(dims[i], dims[i+1])) for i in range(len(dims)-1)])
            self.bs = nn.ParameterList([
                nn.Parameter(torch.zeros(dims[i+1])) if (use_bias if i < len(dims)-2 else bias_out) else nn.Parameter(torch.zeros(dims[i+1]), requires_grad=False)
                for i in range(len(dims)-1)
            ])
            self._init_siren_list(self.ws, self.bs, float(w0))

        elif arch == "mlp_asym_h":
            # Different widths via comma-free H (main) and R (last hidden before out)
            dims = [self.in_dim] + [H] * (L - 1) + [R, 4]
            self.ws = nn.ParameterList([nn.Parameter(torch.empty(dims[i], dims[i+1])) for i in range(len(dims)-1)])
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(dims[i+1])) for i in range(len(dims)-1)])
            self._init_siren_list(self.ws, self.bs, float(w0))

        elif arch == "mlp_res":
            dims = [self.in_dim] + [H] * L + [4]
            self.ws = nn.ParameterList([nn.Parameter(torch.empty(dims[i], dims[i+1])) for i in range(len(dims)-1)])
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(dims[i+1])) for i in range(len(dims)-1)])
            self._init_siren_list(self.ws, self.bs, float(w0))

        elif arch == "mlp_skip":
            # 3->H, (H+3)->H, H->H..., H->4
            dims_in = [self.in_dim, H + self.in_dim] + [H] * (L - 2) + [H]
            dims_out = [H] * L + [4]
            self.ws = nn.ParameterList([nn.Parameter(torch.empty(di, do)) for di, do in zip(dims_in, dims_out)])
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(do)) for do in dims_out])
            self._init_siren_list(self.ws, self.bs, float(w0))

        elif arch == "shared_rec":
            # Input-injected recurrent SIREN: h = sin(h@Wh + x@Wi + b_t) repeated L times
            self.wi = nn.Parameter(torch.empty(self.in_dim, H))
            self.wh = nn.Parameter(torch.empty(H, H))
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(L)])
            self.wo = nn.Parameter(torch.empty(H, 4))
            self.bo = nn.Parameter(torch.zeros(4))
            with torch.no_grad():
                self.wi.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
                c = math.sqrt(6.0 / H) / float(w0)
                self.wh.uniform_(-c, c)
                self.wo.uniform_(-c, c)

        elif arch == "shared_w":
            # First layer Wi,bi; hidden matrix Wh reused (L-1) times with separate biases; output Wo,bo
            self.wi = nn.Parameter(torch.empty(self.in_dim, H))
            self.bi = nn.Parameter(torch.zeros(H))
            self.wh = nn.Parameter(torch.empty(H, H))
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(L - 1)])
            self.wo = nn.Parameter(torch.empty(H, 4))
            self.bo = nn.Parameter(torch.zeros(4))
            with torch.no_grad():
                self.wi.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
                c = math.sqrt(6.0 / H) / float(w0)
                self.wh.uniform_(-c, c)
                self.wo.uniform_(-c, c)

        elif arch == "shared_w_nob":
            # Reuse Wh AND single bias b across (L-1) steps (ultimate param sharing!)
            self.wi = nn.Parameter(torch.empty(self.in_dim, H))
            self.bi = nn.Parameter(torch.zeros(H))
            self.wh = nn.Parameter(torch.empty(H, H))
            self.bh = nn.Parameter(torch.zeros(H))
            self.wo = nn.Parameter(torch.empty(H, 4))
            self.bo = nn.Parameter(torch.zeros(4))
            with torch.no_grad():
                self.wi.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
                c = math.sqrt(6.0 / H) / float(w0)
                self.wh.uniform_(-c, c)
                self.wo.uniform_(-c, c)

        elif arch == "shared_w_film":
            # Reuse Wh across L-1 steps, each step has a tiny learned scalar gain gamma_t and bias b_t
            self.wi = nn.Parameter(torch.empty(self.in_dim, H))
            self.bi = nn.Parameter(torch.zeros(H))
            self.wh = nn.Parameter(torch.empty(H, H))
            self.gammas = nn.Parameter(torch.ones(L - 1))
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(L - 1)])
            self.wo = nn.Parameter(torch.empty(H, 4))
            self.bo = nn.Parameter(torch.zeros(4))
            with torch.no_grad():
                self.wi.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
                c = math.sqrt(6.0 / H) / float(w0)
                self.wh.uniform_(-c, c)
                self.wo.uniform_(-c, c)

        elif arch == "siren_rff":
            B = make_rff_matrix(self.in_dim, K, rff_scale, rff_kind)
            self.register_buffer("B", B)
            dims = [2 * K] + [H] * L + [4]
            self.ws = nn.ParameterList([nn.Parameter(torch.empty(dims[i], dims[i+1])) for i in range(len(dims)-1)])
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(dims[i+1])) for i in range(len(dims)-1)])
            self._init_siren_list(self.ws, self.bs, float(w0))

        elif arch == "lowrank":
            # 3->H, (H->R->H) * (L-1), H->4
            self.wi = nn.Parameter(torch.empty(self.in_dim, H))
            self.bi = nn.Parameter(torch.zeros(H))
            self.us = nn.ParameterList([nn.Parameter(torch.empty(H, R)) for _ in range(L - 1)])
            self.vs = nn.ParameterList([nn.Parameter(torch.empty(R, H)) for _ in range(L - 1)])
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(L - 1)])
            self.wo = nn.Parameter(torch.empty(H, 4))
            self.bo = nn.Parameter(torch.zeros(4))
            with torch.no_grad():
                self.wi.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
                for u, v in zip(self.us, self.vs):
                    u.uniform_(-math.sqrt(3.0 / H), math.sqrt(3.0 / H))
                    c = math.sqrt(6.0 / R) / float(w0)
                    v.uniform_(-c, c)
                self.wo.uniform_(-math.sqrt(6.0 / H) / float(w0), math.sqrt(6.0 / H) / float(w0))

        elif arch == "mlp_sin_skip":
            # Tiny 3->H -> H -> H -> 4 with skip concat at output (H + 3? No, just standard + final sin)
            dims = [self.in_dim] + [H] * L + [4]
            self.ws = nn.ParameterList([nn.Parameter(torch.empty(dims[i], dims[i+1])) for i in range(len(dims)-1)])
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(dims[i+1])) for i in range(len(dims)-1)])
            self._init_siren_list(self.ws, self.bs, float(w0))

        else:
            raise ValueError(arch)

        # Sun shading params (applied to rendered RGB using unit camera pos ro / CAM_R)
        if sun == "none":
            pass
        elif sun == "scalar":
            # rgb *= (1 + c @ s) -> only 3 params!
            self.sun_w = nn.Parameter(torch.zeros(3))
        elif sun == "rgb":
            # rgb *= (1 + c @ S) -> 9 params!
            self.sun_w = nn.Parameter(torch.zeros(3, 3))
        elif sun == "scalar_b":
            # rgb *= (b + c @ s) -> 4 params
            self.sun_w = nn.Parameter(torch.zeros(3))
            self.sun_b = nn.Parameter(torch.tensor(1.0))
        elif sun == "rgb_b":
            # rgb *= (b + c @ S) -> 12 params
            self.sun_w = nn.Parameter(torch.zeros(3, 3))
            self.sun_b = nn.Parameter(torch.ones(3))
        elif sun == "mlp_in":
            # Don't apply post-render; inject unit cam pos into RGB head (needs special handling)
            self.sun_w = nn.Parameter(torch.zeros(3, 3))
        else:
            raise ValueError(sun)

        # Init density bias slightly negative
        with torch.no_grad():
            if hasattr(self, "bs") and not hasattr(self, "bo"):
                self.bs[-1][0] = -1.5 if sigma_act in ("relu", "softplus") else -2.0
            elif hasattr(self, "bo"):
                self.bo[0] = -1.5 if sigma_act in ("relu", "softplus") else -2.0

        # Learnable per-weight-tensor scales for QAT (optional)
        self.qat_mode = "none"
        self.qat_levels = None
        self.qat_E = None

    def _init_siren_list(self, ws, bs, w0):
        with torch.no_grad():
            for i, w in enumerate(ws):
                n = w.shape[0]
                if i == 0:
                    w.uniform_(-1.0 / n, 1.0 / n)
                else:
                    c = math.sqrt(6.0 / n) / w0
                    w.uniform_(-c, c)
                bs[i].zero_()

    def _q(self, w, idx=0, is_bias=False):
        if self.qat_mode == "none" or is_bias and not self.quant_bias:
            return w
        if self.qat_mode == "uniform":
            lv = self.qat_levels[idx] if isinstance(self.qat_levels, (list, tuple)) else self.qat_levels
            return ste_quant_uniform(w, lv)
        elif self.qat_mode == "uniform_std":
            lv = self.qat_levels[idx] if isinstance(self.qat_levels, (list, tuple)) else self.qat_levels
            return ste_quant_learned_std(w, lv, self.qat_clip_sig)
        elif self.qat_mode == "vq":
            if is_bias:
                return ste_quant_uniform(w, 95)
            return ste_vq(w, self.qat_E)
        else:
            return w

    def _norm(self, pts):
        if self.norm == "tight":
            c = torch.tensor(BBOX_CTR, device=pts.device, dtype=pts.dtype)
            r = torch.tensor(BBOX_RAD, device=pts.device, dtype=pts.dtype)
            x = (pts - c) / r
        elif self.norm == "cube":
            x = pts / 1.2
        elif self.norm == "none":
            x = pts
        else:
            raise ValueError(self.norm)
        if self.sym == "none":
            return x
        elif self.sym == "abs":
            return torch.cat([x[..., :1].abs() * 2.0 - 1.0, x[..., 1:]], -1)
        elif self.sym == "soft":
            return torch.cat([x[..., :1].abs() * 2.0 - 1.0, x[..., 1:], x[..., :1]], -1)
        else:
            raise ValueError(self.sym)

    def _act(self, z, first=False):
        if self.act_name == "sin":
            return torch.sin(self.w0 * z)
        elif self.act_name == "sin_all_w1":
            return torch.sin(z)
        elif self.act_name == "sin_relu":
            return torch.sin(self.w0 * z) if first else F.relu(z)
        elif self.act_name == "silu":
            return F.silu(z)
        elif self.act_name == "relu":
            return F.relu(z)
        elif self.act_name == "sin_cos":
            # Half sin, half cos (RFF-like activation!)
            h = z.shape[-1] // 2
            return torch.cat([torch.sin(self.w0 * z[..., :h]), torch.cos(self.w0 * z[..., h:])], -1)
        else:
            raise ValueError(self.act_name)

    def forward_field(self, pts):
        x = self._norm(pts)
        if self.arch in ("mlp", "mlp_asym_h", "mlp_sin_skip"):
            h = self._act(x @ self._q(self.ws[0], 0) + self._q(self.bs[0], 0, True), first=True)
            for i in range(1, len(self.ws) - 1):
                h = self._act(h @ self._q(self.ws[i], i) + self._q(self.bs[i], i, True))
            out = h @ self._q(self.ws[-1], len(self.ws)-1) + self._q(self.bs[-1], len(self.ws)-1, True)

        elif self.arch == "mlp_res":
            h = self._act(x @ self._q(self.ws[0], 0) + self._q(self.bs[0], 0, True), first=True)
            for i in range(1, len(self.ws) - 1):
                h = h + self._act(h @ self._q(self.ws[i], i) + self._q(self.bs[i], i, True))
            out = h @ self._q(self.ws[-1], len(self.ws)-1) + self._q(self.bs[-1], len(self.ws)-1, True)

        elif self.arch == "mlp_skip":
            h = self._act(x @ self._q(self.ws[0], 0) + self._q(self.bs[0], 0, True), first=True)
            h = self._act(torch.cat([h, x], -1) @ self._q(self.ws[1], 1) + self._q(self.bs[1], 1, True))
            for i in range(2, len(self.ws) - 1):
                h = self._act(h @ self._q(self.ws[i], i) + self._q(self.bs[i], i, True))
            out = h @ self._q(self.ws[-1], len(self.ws)-1) + self._q(self.bs[-1], len(self.ws)-1, True)

        elif self.arch == "shared_rec":
            xin = x @ self._q(self.wi, 0)
            h = self._act(xin + self._q(self.bs[0], 0, True), first=True)
            wh = self._q(self.wh, 1)
            for t in range(1, self.L):
                h = self._act(h @ wh + xin + self._q(self.bs[t], t, True))
            out = h @ self._q(self.wo, 2) + self._q(self.bo, 2, True)

        elif self.arch == "shared_w":
            h = self._act(x @ self._q(self.wi, 0) + self._q(self.bi, 0, True), first=True)
            wh = self._q(self.wh, 1)
            for t in range(self.L - 1):
                h = self._act(h @ wh + self._q(self.bs[t], t + 1, True))
            out = h @ self._q(self.wo, 2) + self._q(self.bo, 2, True)

        elif self.arch == "shared_w_nob":
            h = self._act(x @ self._q(self.wi, 0) + self._q(self.bi, 0, True), first=True)
            wh = self._q(self.wh, 1)
            bh = self._q(self.bh, 1, True)
            for _ in range(self.L - 1):
                h = self._act(h @ wh + bh)
            out = h @ self._q(self.wo, 2) + self._q(self.bo, 2, True)

        elif self.arch == "shared_w_film":
            h = self._act(x @ self._q(self.wi, 0) + self._q(self.bi, 0, True), first=True)
            wh = self._q(self.wh, 1)
            for t in range(self.L - 1):
                h = self._act(self.gammas[t] * (h @ wh) + self._q(self.bs[t], t + 1, True))
            out = h @ self._q(self.wo, 2) + self._q(self.bo, 2, True)

        elif self.arch == "siren_rff":
            p = x @ self.B
            h = torch.cat([torch.sin(p), torch.cos(p)], -1)
            for i in range(len(self.ws) - 1):
                h = self._act(h @ self._q(self.ws[i], i) + self._q(self.bs[i], i, True), first=(i == 0))
            out = h @ self._q(self.ws[-1], len(self.ws)-1) + self._q(self.bs[-1], len(self.ws)-1, True)

        elif self.arch == "lowrank":
            h = self._act(x @ self._q(self.wi, 0) + self._q(self.bi, 0, True), first=True)
            for i in range(self.L - 1):
                u = self._q(self.us[i], 1 + 2 * i)
                v = self._q(self.vs[i], 2 + 2 * i)
                b = self._q(self.bs[i], 1 + i, True)
                h = h + self._act((h @ u) @ v + b)
            out = h @ self._q(self.wo, 1 + 2 * (self.L - 1)) + self._q(self.bo, 1 + 2 * (self.L - 1), True)

        else:
            raise ValueError(self.arch)
        return out

    def forward(self, pts, ro=None):
        out = self.forward_field(pts)
        raw_s = out[..., 0]
        raw_c = out[..., 1:]

        if self.color_act == "sigmoid":
            c = torch.sigmoid(raw_c)
        elif self.color_act == "clip_in":
            c = torch.clamp(raw_c, 0.0, 1.0)
        elif self.color_act == "linear":
            c = raw_c
        else:
            raise ValueError(self.color_act)

        if self.sigma_act == "relu":
            s = F.relu(raw_s)
            T = torch.exp(-torch.cumsum(s, -1))
        elif self.sigma_act == "softplus":
            s = F.softplus(raw_s)
            T = torch.exp(-torch.cumsum(s, -1))
        elif self.sigma_act == "exp":
            s = torch.exp(torch.clamp(raw_s, -10.0, 5.0))
            T = torch.exp(-torch.cumsum(s, -1))
        elif self.sigma_act == "sigmoid":
            a = torch.sigmoid(raw_s)
            T = torch.cumprod(1.0 - a, -1)
        else:
            raise ValueError(self.sigma_act)

        T_prev = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], -1)
        w = T_prev - T
        rgb = (w[..., None] * c).sum(-2)

        if self.sun != "none" and ro is not None:
            cn = ro / CAM_R  # unit camera pos (..., 3)
            if self.sun == "scalar":
                mod = (1.0 + (cn * self.sun_w).sum(-1, keepdim=True))
                rgb = rgb * mod
            elif self.sun == "scalar_b":
                mod = (self.sun_b + (cn * self.sun_w).sum(-1, keepdim=True))
                rgb = rgb * mod
            elif self.sun == "rgb":
                mod = (1.0 + cn @ self.sun_w)
                rgb = rgb * mod
            elif self.sun == "rgb_b":
                mod = (self.sun_b + cn @ self.sun_w)
                rgb = rgb * mod
        return rgb


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def render_views(model, ro, rd, near, far, n_samples, chunk=2500):
    V = ro.shape[0]
    t = torch.linspace(near, far, n_samples, device=ro.device)
    preds = []
    with torch.no_grad():
        for v in range(V):
            rd_v = rd[v].reshape(-1, 3)
            ro_v = ro[v]
            out_v = []
            for s in range(0, 10000, chunk):
                pts = ro_v + t[None, :, None] * rd_v[s:s+chunk, None, :]
                out_v.append(model(pts, ro_v[None, :]))
            preds.append(torch.cat(out_v, 0).reshape(100, 100, 3))
    return torch.stack(preds, 0)


def eval_psnr(preds, gt):
    preds_c = torch.clamp(preds, 0.0, 1.0)
    mse = ((preds_c - gt) ** 2).mean(dim=(1, 2, 3))
    psnr = -10.0 * torch.log10(mse.clamp(min=1e-10))
    return float(psnr.mean()), float(psnr.min()), float(psnr.max())


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    tr_imgs, tr_poses, va_imgs, va_poses, focal = load_data(args.val_split, args.use_all)
    tr_ro, tr_rd = precompute_rays(tr_poses, focal, device)
    va_ro, va_rd = precompute_rays(va_poses, focal, device)
    tr_gt = torch.from_numpy(tr_imgs).to(device)
    va_gt = torch.from_numpy(va_imgs).to(device)

    model = TinyNeRFv2(
        arch=args.arch, H=args.H, L=args.L, R=args.R, K=args.K,
        w0=args.w0, w0_learn=args.w0_learn,
        rff_kind=args.rff_kind, rff_scale=args.rff_scale,
        act=args.act, sigma_act=args.sigma_act, color_act=args.color_act,
        sym=args.sym, sun=args.sun, norm=args.norm,
    ).to(device)

    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"], strict=False)

    # Setup QAT
    model.qat_mode = args.qat
    model.quant_bias = args.quant_bias
    model.qat_clip_sig = args.clip_sig
    if args.qat in ("uniform", "uniform_std"):
        if "," in args.levels:
            model.qat_levels = [int(x) for x in args.levels.split(",")]
        else:
            model.qat_levels = int(args.levels)
    elif args.qat == "vq":
        model.qat_E = HashCodebook.build(args.vq_M, args.vq_kind, args.vq_base, args.vq_start, device=device)

    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    V = tr_gt.shape[0]
    B = args.batch_rays
    ro_flat = tr_ro[:, None, None, :].expand(V, 100, 100, 3).reshape(-1, 3)
    rd_flat = tr_rd.reshape(-1, 3)
    gt_flat = tr_gt.reshape(-1, 3)
    M = ro_flat.shape[0]

    t_lin = torch.linspace(args.near, args.far, args.N, device=device)
    dt = (args.far - args.near) / (args.N - 1) if args.N > 1 else 0.0

    t0 = time.time()
    best_psnr = -1.0
    best_state = None
    best_min = 0.0
    best_max = 0.0

    # Optional delayed QAT start
    qat_start = args.qat_start
    orig_qat = model.qat_mode
    if qat_start > 0:
        model.qat_mode = "none"

    for step in range(1, args.steps + 1):
        if qat_start > 0 and step == qat_start:
            model.qat_mode = orig_qat

        idx = torch.randint(0, M, (B,), device=device)
        ro_b = ro_flat[idx]
        rd_b = rd_flat[idx]
        gt_b = gt_flat[idx]

        if args.jitter:
            t_j = t_lin[None, :] + (torch.rand(B, args.N, device=device) - 0.5) * dt
            pts = ro_b[:, None, :] + t_j[:, :, None] * rd_b[:, None, :]
        else:
            pts = ro_b[:, None, :] + t_lin[None, :, None] * rd_b[:, None, :]

        pred = model(pts, ro_b)
        loss = F.mse_loss(pred, gt_b)
        if args.wd_l1 > 0:
            for p in model.parameters():
                if p.ndim >= 2:
                    loss = loss + args.wd_l1 * p.abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            # Evaluate on fixed grid (exact match to inference!)
            preds = render_views(model, va_ro, va_rd, args.near, args.far, args.N)
            pm, pmin, pmax = eval_psnr(preds, va_gt)
            if pm >= best_psnr and (step >= qat_start or qat_start == 0):
                best_psnr, best_min, best_max = pm, pmin, pmax
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if args.verbose:
                print(f"step {step:5d}/{args.steps} | loss {loss.item():.5f} | val {pm:.2f} (min {pmin:.2f}, max {pmax:.2f}) | {time.time()-t0:.1f}s", flush=True)

    elapsed = time.time() - t0
    tag = f"qat={orig_qat}({args.levels if orig_qat!='vq' else args.vq_M})" if orig_qat != "none" else "fp32"
    print(
        f"RESULT arch={args.arch} H={args.H} L={args.L} R={args.R} K={args.K} w0={args.w0} "
        f"sig={args.sigma_act} col={args.color_act} sym={args.sym} sun={args.sun} N={args.N} "
        f"{tag} params={n_params} val={best_psnr:.2f} (min {best_min:.2f}, max {best_max:.2f}) time={elapsed:.1f}s",
        flush=True,
    )
    if args.save and best_state is not None:
        torch.save({
            "state": best_state, "args": vars(args),
            "params": n_params, "val_psnr": best_psnr,
            "val_min": best_min, "val_max": best_max,
        }, args.save)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="mlp")
    p.add_argument("--H", type=int, default=12)
    p.add_argument("--L", type=int, default=3)
    p.add_argument("--R", type=int, default=6)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--w0", type=float, default=3.0)
    p.add_argument("--w0_learn", action="store_true")
    p.add_argument("--rff_kind", default="det_gold")
    p.add_argument("--rff_scale", type=float, default=2.5)
    p.add_argument("--act", default="sin")
    p.add_argument("--sigma_act", default="softplus")
    p.add_argument("--color_act", default="clip_in")
    p.add_argument("--sym", default="abs")
    p.add_argument("--sun", default="none")
    p.add_argument("--norm", default="tight")
    p.add_argument("--near", type=float, default=2.8)
    p.add_argument("--far", type=float, default=5.4)
    p.add_argument("--N", type=int, default=32)
    p.add_argument("--batch_rays", type=int, default=1024)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd_l1", type=float, default=0.0)
    p.add_argument("--jitter", action="store_true")
    p.add_argument("--val_split", type=int, default=10)
    p.add_argument("--use_all", action="store_true")
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--save", default="")
    p.add_argument("--init_ckpt", default="")
    p.add_argument("--qat", default="none")
    p.add_argument("--levels", default="20")
    p.add_argument("--clip_sig", type=float, default=2.8)
    p.add_argument("--quant_bias", action="store_true")
    p.add_argument("--qat_start", type=int, default=0)
    p.add_argument("--vq_M", type=int, default=2)
    p.add_argument("--vq_kind", default="sinsin")
    p.add_argument("--vq_base", type=int, default=95)
    p.add_argument("--vq_start", type=int, default=32)
    train(p.parse_args())
