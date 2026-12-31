"""Unified pure coordinate-MLP NeRF architectures for smolNeRF (< 7,977 B).
Supports:
  - untied, weight-tied (recurrent with per-step bias + skip), 2-tied alternating
  - PE (dyadic 2^k*pi) + SiLU/ReLU/Sin, SIREN, FINER
  - View-dependent color heads (lin_d, sh2_lin, mlp_direct, mlp)
  - Exact ray-AABB slab intersection with precomputed tn/tf
  - Exact trainable-param naming compatible with QuantPureNeRF & export!
"""
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_PATH = Path("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
# Tight visual hull bbox (padded ~0.03-0.05) from train_data.npz analysis
BMIN = np.array([-0.68, -1.18, -0.60], dtype=np.float32)
BMAX = np.array([0.68, 1.20, 1.05], dtype=np.float32)
BCENTER = 0.5 * (BMIN + BMAX)
BHALF = 0.5 * (BMAX - BMIN)


def ray_aabb_np(o, d, bmin=BMIN, bmax=BMAX, t_min_clip=0.5):
    inv = 1.0 / np.where(np.abs(d) < 1e-8, 1e-8, d)
    t0 = (bmin - o) * inv
    t1 = (bmax - o) * inv
    tn = np.maximum(np.minimum(t0, t1).min(-1) if False else np.minimum(t0, t1).max(-1), t_min_clip)
    tf = np.maximum(t0, t1).min(-1)
    hit = tf > tn + 1e-4
    return tn.astype(np.float32), tf.astype(np.float32), hit


def load_dataset(use_all=False, val_step=10):
    d = np.load(TRAIN_PATH)
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    i, j = np.meshgrid(np.arange(100, dtype=np.float32), np.arange(100, dtype=np.float32), indexing="xy")
    dirs_cam = np.stack([(i - 50.0) / focal, -(j - 50.0) / focal, -np.ones_like(i)], -1)
    rays_o = np.broadcast_to(poses[:, None, None, :3, 3], (100, 100, 100, 3)).copy()
    rays_d = np.matmul(dirs_cam[None], np.swapaxes(poses[:, :3, :3], -1, -2)[:, None]).astype(np.float32)
    if use_all:
        tr_idx = np.arange(100)
        va_idx = np.arange(5, 100, val_step)  # monitor only
    else:
        va_idx = np.arange(5, 100, val_step)
        tr_idx = np.setdiff1d(np.arange(100), va_idx)
    return imgs, rays_o, rays_d, tr_idx, va_idx, poses, focal


class SmolHiFiNeRF(nn.Module):
    def __init__(
        self,
        enc="pe",          # 'pe', 'siren', 'finer'
        tie="untied",      # 'untied', 'tied', 'tied2'
        H=64,
        depth=4,           # number of hidden layers (after input layer)
        L_pe=6,
        act="sin",         # 'silu', 'relu', 'sin', 'finer'
        view_mode="mlp_direct",  # 'none', 'lin_d', 'mlp_direct', 'mlp', 'sh2_lin'
        H_c=16,
        skip_g=True,       # inject input embedding g at every recurrent/hidden layer
        per_step_b=True,   # separate bias per step for tied modes
        omega0=15.0,
        omega_h=1.0,
        sigma_act="exp",
        pe_freq_base=2.0,
    ):
        super().__init__()
        self.enc = enc
        self.tie = tie
        self.H = H
        self.depth = depth
        self.L_pe = L_pe
        self.act_name = act
        self.view_mode = view_mode
        self.H_c = H_c
        self.skip_g = skip_g
        self.per_step_b = per_step_b
        self.omega0 = omega0
        self.omega_h = omega_h
        self.sigma_act = sigma_act
        self.pe_freq_base = pe_freq_base

        self.register_buffer("bcenter", torch.tensor(BCENTER, dtype=torch.float32))
        self.register_buffer("bhalf", torch.tensor(BHALF, dtype=torch.float32))

        if enc == "pe":
            in_dim = 3 + 6 * L_pe
        elif enc in ("siren", "finer"):
            in_dim = 3
        else:
            raise ValueError(enc)
        self.in_dim = in_dim

        # Input projection -> H
        self.in_w = nn.Parameter(torch.empty(in_dim, H))
        self.in_b = nn.Parameter(torch.zeros(H))
        if enc in ("siren", "finer"):
            nn.init.uniform_(self.in_w, -1.0 / in_dim, 1.0 / in_dim)
        else:
            nn.init.xavier_uniform_(self.in_w)

        # Hidden matrices
        if tie == "untied":
            self.h_ws = nn.ParameterList()
            self.h_bs = nn.ParameterList()
            for l in range(depth):
                w = nn.Parameter(torch.empty(H, H))
                if act in ("sin", "finer") or enc in ("siren", "finer"):
                    c = math.sqrt(6.0 / H) / omega_h
                    nn.init.uniform_(w, -c, c)
                else:
                    nn.init.kaiming_uniform_(w, a=math.sqrt(5))
                self.h_ws.append(w)
                self.h_bs.append(nn.Parameter(torch.zeros(H)))
        elif tie == "tied":
            w = nn.Parameter(torch.empty(H, H))
            if act in ("sin", "finer") or enc in ("siren", "finer"):
                c = math.sqrt(6.0 / H) / omega_h
                nn.init.uniform_(w, -c, c)
            else:
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            self.h_ws = nn.ParameterList([w])
            nb = depth if per_step_b else 1
            self.h_bs = nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(nb)])
        elif tie == "tied2":
            self.h_ws = nn.ParameterList()
            for _ in range(2):
                w = nn.Parameter(torch.empty(H, H))
                if act in ("sin", "finer") or enc in ("siren", "finer"):
                    c = math.sqrt(6.0 / H) / omega_h
                    nn.init.uniform_(w, -c, c)
                else:
                    nn.init.kaiming_uniform_(w, a=math.sqrt(5))
                self.h_ws.append(w)
            nb = depth if per_step_b else 2
            self.h_bs = nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(nb)])
        else:
            raise ValueError(tie)

        # Output / view-dependent head
        if view_mode == "none":
            self.head_w = nn.Parameter(torch.empty(H, 4))
            self.head_b = nn.Parameter(torch.tensor([-1.5, 0.0, 0.0, 0.0]))
            nn.init.xavier_uniform_(self.head_w)
        elif view_mode == "lin_d":
            self.head_w = nn.Parameter(torch.empty(H, 4))
            self.head_b = nn.Parameter(torch.tensor([-1.5, 0.0, 0.0, 0.0]))
            self.d_w = nn.Parameter(torch.zeros(3, 3))
            nn.init.xavier_uniform_(self.head_w)
        elif view_mode == "sh2_lin":
            self.head_w = nn.Parameter(torch.empty(H, 4))
            self.head_b = nn.Parameter(torch.tensor([-1.5, 0.0, 0.0, 0.0]))
            self.d_w = nn.Parameter(torch.zeros(9, 3))
            nn.init.xavier_uniform_(self.head_w)
        elif view_mode == "mlp_direct":
            self.sig_w = nn.Parameter(torch.empty(H, 1))
            self.sig_b = nn.Parameter(torch.tensor([-1.5]))
            self.c1_w = nn.Parameter(torch.empty(H + 3, H_c))
            self.c1_b = nn.Parameter(torch.zeros(H_c))
            self.c2_w = nn.Parameter(torch.empty(H_c, 3))
            self.c2_b = nn.Parameter(torch.zeros(3))
            nn.init.xavier_uniform_(self.sig_w)
            nn.init.xavier_uniform_(self.c1_w)
            nn.init.xavier_uniform_(self.c2_w)
        elif view_mode == "mlp":
            self.sig_w = nn.Parameter(torch.empty(H, 1))
            self.sig_b = nn.Parameter(torch.tensor([-1.5]))
            self.f_w = nn.Parameter(torch.empty(H, H_c))
            self.f_b = nn.Parameter(torch.zeros(H_c))
            self.c1_w = nn.Parameter(torch.empty(H_c + 3, H_c))
            self.c1_b = nn.Parameter(torch.zeros(H_c))
            self.c2_w = nn.Parameter(torch.empty(H_c, 3))
            self.c2_b = nn.Parameter(torch.zeros(3))
            for w in (self.sig_w, self.f_w, self.c1_w, self.c2_w):
                nn.init.xavier_uniform_(w)
        else:
            raise ValueError(view_mode)

    def _act(self, z, first=False):
        if self.enc == "finer":
            w = self.omega0 if first else self.omega_h
            return torch.sin(w * (z.abs().detach() + 1.0) * z)
        if self.enc == "siren" and first:
            return torch.sin(self.omega0 * z)
        if self.act_name == "sin":
            return torch.sin(self.omega_h * z) if not first else torch.sin(z)
        if self.act_name == "silu":
            return F.silu(z)
        if self.act_name == "relu":
            return F.relu(z)
        if self.act_name == "gelu":
            return F.gelu(z)
        raise ValueError(self.act_name)

    def encode_x(self, x):
        x = (x - self.bcenter) / self.bhalf
        if self.enc == "pe":
            out = [x]
            for k in range(self.L_pe):
                freq = (self.pe_freq_base ** k) * math.pi
                out.append(torch.sin(freq * x))
                out.append(torch.cos(freq * x))
            return torch.cat(out, dim=-1)
        return x

    def forward(self, x, d_unit):
        q = self.encode_x(x)
        g = self._act(q @ self.in_w + self.in_b, first=True)
        h = g
        nw = len(self.h_ws)
        nb = len(self.h_bs)
        for l in range(self.depth):
            w = self.h_ws[l % nw]
            b = self.h_bs[l % nb]
            z = h @ w + b
            if self.skip_g:
                z = z + g
            h = self._act(z, first=False)

        if self.view_mode == "none":
            out = h @ self.head_w + self.head_b
            raw_s, raw_c = out[..., 0], out[..., 1:]
        elif self.view_mode == "lin_d":
            out = h @ self.head_w + self.head_b
            raw_s, raw_c = out[..., 0], out[..., 1:] + d_unit @ self.d_w
        elif self.view_mode == "sh2_lin":
            out = h @ self.head_w + self.head_b
            dx, dy, dz = d_unit[..., 0:1], d_unit[..., 1:2], d_unit[..., 2:3]
            d2 = torch.cat([d_unit, dx*dx, dy*dy, dz*dz, dx*dy, dx*dz, dy*dz], -1)
            raw_s, raw_c = out[..., 0], out[..., 1:] + d2 @ self.d_w
        elif self.view_mode == "mlp_direct":
            raw_s = (h @ self.sig_w + self.sig_b).squeeze(-1)
            ch = F.silu(torch.cat([h, d_unit], -1) @ self.c1_w + self.c1_b)
            raw_c = ch @ self.c2_w + self.c2_b
        elif self.view_mode == "mlp":
            raw_s = (h @ self.sig_w + self.sig_b).squeeze(-1)
            fe = h @ self.f_w + self.f_b
            ch = F.silu(torch.cat([fe, d_unit], -1) @ self.c1_w + self.c1_b)
            raw_c = ch @ self.c2_w + self.c2_b
        else:
            raise ValueError(self.view_mode)

        if self.sigma_act == "exp":
            sigma = torch.exp(raw_s.clamp(-10.0, 5.0))
        elif self.sigma_act == "softplus":
            sigma = F.softplus(raw_s)
        else:
            sigma = F.relu(raw_s)
        rgb = torch.sigmoid(raw_c)
        return sigma, rgb

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def get_config(self):
        return {
            "enc": self.enc, "tie": self.tie, "H": self.H, "depth": self.depth,
            "L_pe": self.L_pe, "act": self.act_name, "view_mode": self.view_mode,
            "H_c": self.H_c, "skip_g": self.skip_g, "per_step_b": self.per_step_b,
            "omega0": self.omega0, "omega_h": self.omega_h, "sigma_act": self.sigma_act,
            "pe_freq_base": self.pe_freq_base,
        }


def render_precomp(model, o, d, d_norm, d_unit, tn, tf, N=48, jitter=False, func_call=None):
    """Fast volume render on already-AABB-filtered hit rays (B, 3)."""
    B = o.shape[0]
    device = o.device
    dt = (tf - tn) / N  # (B,)
    bins = torch.arange(N, device=device, dtype=torch.float32)[None, :]
    if jitter:
        bins = bins + torch.rand((B, N), device=device)
    else:
        bins = bins + 0.5
    t = tn[:, None] + bins * dt[:, None]  # (B, N)
    pts = o[:, None, :] + d[:, None, :] * t[:, :, None]  # (B, N, 3)
    du = d_unit[:, None, :].expand_as(pts)
    if func_call is not None:
        sigma, rgb = func_call(pts, du)
    else:
        sigma, rgb = model(pts, du)
    s_val = sigma * (dt * d_norm)[:, None]
    alpha = 1.0 - torch.exp(-s_val)
    cum = torch.cumsum(s_val, dim=-1)
    w = torch.exp(-(cum - s_val)) * alpha
    return (w[:, :, None] * rgb).sum(dim=1)


@torch.no_grad()
def eval_views_fast(model, imgs, rays_o, rays_d, idx, device, N=48, func_call=None):
    model.eval()
    psnrs = []
    for v in idx:
        o = rays_o[v].reshape(-1, 3)
        d = rays_d[v].reshape(-1, 3)
        tn, tf, hit = ray_aabb_np(o, d)
        pred = np.zeros((10000, 3), dtype=np.float32)
        if hit.any():
            ho = torch.from_numpy(o[hit]).to(device)
            hd = torch.from_numpy(d[hit]).to(device)
            hdn = torch.norm(hd, dim=-1)
            hdu = hd / hdn[:, None]
            htn = torch.from_numpy(tn[hit]).to(device)
            htf = torch.from_numpy(tf[hit]).to(device)
            out = render_precomp(model, ho, hd, hdn, hdu, htn, htf, N=N, jitter=False, func_call=func_call)
            pred[hit] = out.clamp(0, 1).cpu().numpy()
        mse = float(np.mean((pred.reshape(100, 100, 3) - imgs[v]) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))
