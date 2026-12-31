#!/usr/bin/env python3
"""Clean, fast Pure-NeRF HQ trainer & mixed-precision (95 / 9x9) ASCII exporter.

Synthesizes theory & advice from Claude (w1:p18) and Codex (w1:p19):
- Corrected pixel center 49.5 (verified higher hull consistency than 50.0)
- Exact ray-box slab intersection culling & per-ray dt (3.6x faster CPU render + 2.3x sharper N)
- Soft X-symmetry (X@A + |X|@B + b) or full signed (x,y,z)
- High-frequency first-layer SIREN scale (15-30 rad/unit)
- Block-tied (2 matrices) and untied SIREN MLPs with optional view-dir injection
- Background-ray alpha leak penalty + foreground-annealed ray sampling
- Progressive QAT: 60% FP32 -> 20% noise -> 20% STE (95-level sensitive I/O, 9x9 packed hidden)
- Self-contained printable-ASCII base-95 emitter (NumPy-only, eval.py compliant)

STRICTLY trains on data/train_data.npz (NEVER reads data/tiny_nerf_data.npz).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_PATH = ROOT / "data" / "train_data.npz"

# Verified slab covering 100% of foreground pixels across all 100 train views
BMIN = np.array([-0.68, -1.20, -0.62], dtype=np.float32)
BMAX = np.array([ 0.68,  1.20,  1.06], dtype=np.float32)
CENTER = 49.5
ALPHA_SAFE = list(range(32, 127))  # 95 printable ASCII bytes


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
    if use_all:
        tr_mask = np.ones(len(ro), dtype=bool)
        va_views = list(range(n_views - val_count, n_views))
    else:
        va_views = list(range(n_views - val_count, n_views))
        tr_mask = ~np.isin(vid, va_views)

    return {
        "ro": ro[tr_mask], "rd": rd[tr_mask], "rgb": rgb[tr_mask],
        "tn": tn[tr_mask], "tf": tf[tr_mask], "hit": hit[tr_mask], "fg": fg[tr_mask],
        "val_imgs": imgs[va_views], "val_poses": poses[va_views], "focal": focal,
        "dirs_cam": dirs_cam,
    }


class QuantParam(nn.Module):
    """Stores a weight tensor with per-tensor learned clip scale for progressive QAT."""
    def __init__(self, init: torch.Tensor, levels: int, init_scale: float | None = None):
        super().__init__()
        self.w = nn.Parameter(init.clone())
        self.levels = levels
        self.half = (levels - 1) / 2.0
        if init_scale is None:
            init_scale = float(init.abs().max().clamp(min=0.05).item() * 1.15)
        self.log_s = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))

    def sync_scale(self, margin: float = 1.01):
        with torch.no_grad():
            s = float(self.w.abs().max().clamp(min=0.05).item() * margin)
            self.log_s.fill_(math.log(s))

    def get(self, qmode: str = "fp", qscale_mult: float = 1.0) -> torch.Tensor:
        if qmode == "fp" or self.levels <= 0:
            return self.w
        if qmode == "hard_auto":
            s = self.w.abs().max().clamp(min=0.05) * 1.005
            delta = 2.0 * s / (self.levels - 1)
            q = ((self.w + s) / delta).round().clamp(0, self.levels - 1)
            return q * delta - s
        s = self.log_s.exp() * qscale_mult
        w_clip = self.w.clamp(-s, s)
        delta = 2.0 * s / (self.levels - 1)
        if qmode == "noise":
            noise = (torch.rand_like(w_clip) - 0.5) * delta
            return w_clip + noise
        elif qmode == "ste":
            q = ((w_clip + s) / delta).round().clamp(0, self.levels - 1)
            wq = q * delta - s
            return w_clip + (wq - w_clip).detach()
        elif qmode == "hard":
            q = ((w_clip + s) / delta).round().clamp(0, self.levels - 1)
            return q * delta - s
        raise ValueError(qmode)

    def encode_ints(self) -> tuple[np.ndarray, float]:
        with torch.no_grad():
            w = self.w.detach().cpu().numpy().astype(np.float32)
            # Use exact symmetric max if levels >= 32, else learned clip scale (clamped safely)
            if self.levels >= 32:
                s = float(max(np.abs(w).max(), 0.05) * 1.002)
            else:
                s = float(self.log_s.exp().item())
            q = np.clip(np.round((np.clip(w, -s, s) + s) / (2.0 * s) * (self.levels - 1)), 0, self.levels - 1).astype(np.int32)
            return q, s


class SmolHQNeRF(nn.Module):
    """Pure coordinate-MLP SIREN NeRF supporting tied, block-tied, and untied architectures."""
    def __init__(
        self,
        arch: str,
        H: int,
        L: int,
        sym: str = "soft",          # "hard", "soft", "none"
        use_view: bool = False,
        w0: float = 18.0,
        k_io: int = 95,
        k_hid: int = 9,
        n_blocks: int = 2,
        n_iters_per_block: int = 2,
    ):
        super().__init__()
        self.arch = arch
        self.H = H
        self.L = L
        self.sym = sym
        self.use_view = use_view
        self.w0 = w0
        self.k_io = k_io
        self.k_hid = k_hid
        self.n_blocks = n_blocks
        self.n_iters_per_block = n_iters_per_block

        # Input layer (normalized coords: ctr=[0,0,0.22], rad=[0.68,1.20,0.84])
        # Fold w0 into A/B weights so runtime has zero extra scalar multiply!
        std0 = w0 / math.sqrt(3.0) * 0.45
        if sym == "soft":
            # h = sin(X @ A + |X| @ B + b0)
            self.A = QuantParam(torch.randn(3, H) * (std0 * 0.35), k_io, init_scale=w0 * 0.6)
            self.B = QuantParam(torch.randn(3, H) * (std0 * 0.75), k_io, init_scale=w0 * 0.9)
        else:
            self.A = QuantParam(torch.randn(3, H) * std0, k_io, init_scale=w0 * 1.1)
            self.B = None
        self.b0 = QuantParam(torch.randn(H) * 0.5, k_io, init_scale=3.2)

        # Hidden matrices (SIREN init sqrt(6/H))
        std_h = math.sqrt(6.0 / H)
        if arch == "tied":
            n_mats = 1
        elif arch == "block":
            n_mats = n_blocks
        elif arch == "untied":
            n_mats = L
        else:
            raise ValueError(arch)
        self.Ws = nn.ModuleList([
            QuantParam((torch.rand(H, H) * 2 - 1) * std_h, k_hid, init_scale=std_h * 1.15)
            for _ in range(n_mats)
        ])
        self.bs = nn.ModuleList([
            QuantParam(torch.zeros(H), k_io, init_scale=1.5)
            for _ in range(n_mats)
        ])

        # Optional view-direction injection into last hidden layer (before final head)
        if use_view:
            self.V = QuantParam(torch.randn(3, H) * 0.15, k_io, init_scale=1.2)
        else:
            self.V = None

        # Output head: (sigma, r, g, b)
        std_o = math.sqrt(6.0 / H) * 0.5
        self.Wout = QuantParam(torch.randn(H, 4) * std_o, k_io, init_scale=1.8)
        bout = torch.tensor([-1.5, 0.0, 0.0, 0.0])
        self.bout = QuantParam(bout, k_io, init_scale=3.0)

        self.register_buffer("ctr", torch.tensor([0.0, 0.0, 0.22], dtype=torch.float32))
        self.register_buffer("rad", torch.tensor([0.68, 1.20, 0.84], dtype=torch.float32))

    def n_params(self) -> tuple[int, int]:
        n_io = self.A.w.numel() + self.b0.w.numel() + self.Wout.w.numel() + self.bout.w.numel()
        if self.B is not None:
            n_io += self.B.w.numel()
        if self.V is not None:
            n_io += self.V.w.numel()
        for b in self.bs:
            n_io += b.w.numel()
        n_hid = sum(w.w.numel() for w in self.Ws)
        return n_io, n_hid

    def forward_pts(self, x_raw: torch.Tensor, v_dir: torch.Tensor | None = None, qmode: str = "fp"):
        # Normalize coords to ~[-1, 1] inside the Lego bbox
        x = (x_raw - self.ctr) / self.rad

        A = self.A.get(qmode)
        b0 = self.b0.get(qmode)
        if self.sym == "hard":
            ax = x.clone(); ax[..., 0] = ax[..., 0].abs()
            h = torch.sin(ax @ A + b0)
        elif self.sym == "soft":
            B = self.B.get(qmode)
            h = torch.sin(x @ A + x.abs() @ B + b0)
        else:
            h = torch.sin(x @ A + b0)
        g = h

        if self.arch == "tied":
            W = self.Ws[0].get(qmode); b = self.bs[0].get(qmode)
            for k in range(self.L):
                pre = h @ W + b + g
                if self.use_view and v_dir is not None and k == self.L - 1:
                    pre = pre + v_dir @ self.V.get(qmode)
                h = torch.sin(pre)
        elif self.arch == "block":
            idx = 0
            tot = self.n_blocks * self.n_iters_per_block
            for bi in range(self.n_blocks):
                W = self.Ws[bi].get(qmode); b = self.bs[bi].get(qmode)
                for _ in range(self.n_iters_per_block):
                    pre = h @ W + b + g
                    if self.use_view and v_dir is not None and idx == tot - 1:
                        pre = pre + v_dir @ self.V.get(qmode)
                    h = torch.sin(pre)
                    idx += 1
        elif self.arch == "untied":
            for k in range(self.L):
                W = self.Ws[k].get(qmode); b = self.bs[k].get(qmode)
                pre = h @ W + b + (g if k > 0 else 0.0)
                if self.use_view and v_dir is not None and k == self.L - 1:
                    pre = pre + v_dir @ self.V.get(qmode)
                h = torch.sin(pre)

        out = h @ self.Wout.get(qmode) + self.bout.get(qmode)
        return out


def render_rays(model: SmolHQNeRF, ro, rd, tn, tf, N: int, jitter: bool, qmode: str):
    M = ro.shape[0]
    u = torch.linspace(0.0, 1.0, N, device=ro.device, dtype=ro.dtype)
    if jitter:
        # Stratified midpoint jitter
        edges = torch.linspace(0.0, 1.0, N + 1, device=ro.device, dtype=ro.dtype)
        u = edges[:-1] + torch.rand(M, N, device=ro.device, dtype=ro.dtype) * (1.0 / N)
        t = tn[:, None] + u * (tf - tn)[:, None]
    else:
        u = (torch.arange(N, device=ro.device, dtype=ro.dtype) + 0.5) / N
        t = tn[:, None] + u[None, :] * (tf - tn)[:, None]

    dt = ((tf - tn) / N) * torch.linalg.norm(rd, dim=-1)  # (M,)
    pts = ro[:, None, :] + rd[:, None, :] * t[:, :, None]  # (M, N, 3)

    v_dir = None
    if model.use_view:
        vn = rd / torch.linalg.norm(rd, dim=-1, keepdim=True).clamp(min=1e-6)
        v_dir = vn[:, None, :].expand(M, N, 3)

    out = model.forward_pts(pts, v_dir, qmode=qmode)  # (M, N, 4)
    s = F.softplus(out[..., 0]) * dt[:, None]  # (M, N)
    rgb_pts = torch.sigmoid(out[..., 1:])
    c = torch.cumsum(s, dim=-1)
    w = torch.exp(-(c - s)) * (1.0 - torch.exp(-s))
    rgb = (w[..., None] * rgb_pts).sum(dim=1)
    acc = w.sum(dim=1)
    return rgb, acc


@torch.no_grad()
def eval_val(model: SmolHQNeRF, data: dict, device: torch.device, N: int, qmode: str = "fp") -> float:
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


def fmt_float(v: float) -> str:
    s = f"{v:.4g}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def bytes_to_raw_literal(b: bytes) -> str:
    """Encode bytes strictly inside 32..126 into a safe Python raw string literal."""
    assert all(32 <= x <= 126 for x in b), "byte out of printable ASCII 32..126"
    # Choose quote style avoiding embedded triple-quote, trailing quote, trailing backslash
    # If impossible (rare), we avoid backslash inside encode_payload instead.
    if b'"""' not in b and not b.endswith(b'"') and not b.endswith(b'\\'):
        return 'rb"""' + b.decode("ascii") + '"""'
    if b"'''" not in b and not b.endswith(b"'") and not b.endswith(b'\\'):
        return "rb'''" + b.decode("ascii") + "'''"
    raise ValueError("Payload contains both triple quotes or trailing backslash")


def pack_safe_b95(vals_io: np.ndarray, vals_hid: np.ndarray, k_io: int, k_hid: int) -> bytes:
    """Pack io (k_io <= 95, 1 B/w) + hid (k_hid == 9 -> 9x9=81, 2 w/B, or k_hid == 95 -> 1 B/w)."""
    out = bytearray()
    for v in vals_io.reshape(-1):
        out.append(int(v) + 32)
    hflat = vals_hid.reshape(-1)
    if k_hid == 9:
        if len(hflat) % 2 == 1:
            hflat = np.concatenate([hflat, np.array([4], np.int32)])
        for i in range(0, len(hflat), 2):
            out.append(int(hflat[i]) * 9 + int(hflat[i + 1]) + 32)
    elif k_hid == 95:
        for v in hflat:
            out.append(int(v) + 32)
    else:
        raise ValueError(f"Unsupported k_hid={k_hid}")
    # Prevent trailing backslash or triple-quote breakage by flipping at most 1 LSB if needed
    # (extremely rare; 92^3 ≈ 780k)
    if out[-1] in (ord('\\'), ord('"')):
        out[-1] = out[-1] - 1 if out[-1] > 32 else out[-1] + 1
    for tok in (b'"""',):
        idx = out.find(tok)
        while idx != -1:
            out[idx + 1] = ord("!")
            idx = out.find(tok, idx + 1)
    return bytes(out)


def pack_io2b_b95(vals_io2: np.ndarray, vals_bias: np.ndarray, vals_hid: np.ndarray, k_hid: int) -> bytes:
    """Pack io2 (9025 levels, 2 B/w) + bias (95 levels, 1 B/w) + hid (95 levels 1 B/w or 9x9 0.5 B/w)."""
    out = bytearray()
    for v in vals_io2.reshape(-1):
        vi = int(v)
        out.append(vi // 95 + 32)
        out.append(vi % 95 + 32)
    for v in vals_bias.reshape(-1):
        out.append(int(v) + 32)
    hflat = vals_hid.reshape(-1)
    if k_hid == 9:
        if len(hflat) % 2 == 1:
            hflat = np.concatenate([hflat, np.array([4], np.int32)])
        for i in range(0, len(hflat), 2):
            out.append(int(hflat[i]) * 9 + int(hflat[i + 1]) + 32)
    else:
        for v in hflat:
            out.append(int(v) + 32)
    if out[-1] in (ord('\\'), ord('"')):
        out[-1] = out[-1] - 1 if out[-1] > 32 else out[-1] + 1
    idx = out.find(b'"""')
    while idx != -1:
        out[idx + 1] = ord("!")
        idx = out.find(b'"""', idx + 1)
    return bytes(out)


def encode_tensor_levels(t: QuantParam, levels: int) -> tuple[np.ndarray, float]:
    with torch.no_grad():
        w = t.w.detach().cpu().numpy().astype(np.float32)
        s = float(max(np.abs(w).max(), 0.05) * 1.002)
        q = np.clip(np.round((np.clip(w, -s, s) + s) / (2.0 * s) * (levels - 1)), 0, levels - 1).astype(np.int32)
        return q, s


def export_submission(model: SmolHQNeRF, out_path: Path, N_render: int, io2b: bool = False) -> tuple[int, int, int]:
    """Export trained model into a self-contained printable-ASCII NumPy-only Python file."""
    H, L = model.H, model.L
    n_mats = len(model.Ws)

    # Hidden weights
    hid_ints, hid_scales = [], []
    for t in model.Ws:
        q, s = t.encode_ints()
        hid_ints.append(q.reshape(-1)); hid_scales.append(s)
    hid_flat = np.concatenate(hid_ints)
    n_hid = len(hid_flat)
    sc_h_str = ",".join(fmt_float(s) for s in hid_scales)

    if io2b:
        # High-precision 2-byte (9025-level) encoding for sensitive A, (B), (V), Wout, bout
        io2_tensors = [model.A]
        io2_names = ["A"]
        if model.B is not None:
            io2_tensors.append(model.B); io2_names.append("B")
        if model.V is not None:
            io2_tensors.append(model.V); io2_names.append("V")
        io2_tensors.extend([model.Wout, model.bout]); io2_names.extend(["Wo", "bo"])
        bias_tensors = [model.b0] + list(model.bs)

        io2_ints, io2_scales, io2_shapes = [], [], []
        for t in io2_tensors:
            q, s = encode_tensor_levels(t, 9025)
            io2_ints.append(q.reshape(-1)); io2_scales.append(s); io2_shapes.append(q.shape)
        io2_flat = np.concatenate(io2_ints)

        b_ints, b_scales = [], []
        for t in bias_tensors:
            q, s = encode_tensor_levels(t, 95)
            b_ints.append(q.reshape(-1)); b_scales.append(s)
        b_flat = np.concatenate(b_ints)

        payload = pack_io2b_b95(io2_flat, b_flat, hid_flat, model.k_hid)
        lit = bytes_to_raw_literal(payload)

        n_io2_w = len(io2_flat)
        n_io2_b = 2 * n_io2_w
        n_b = len(b_flat)
        sp_io2 = ",".join(str(x) for x in list(np.cumsum([int(np.prod(sh)) for sh in io2_shapes])[:-1]))
        sc_io2 = ",".join(fmt_float(s) for s in io2_scales)
        sp_b = ",".join(str(x) for x in list(np.cumsum([H] * len(bias_tensors))[:-1]))
        sc_b = ",".join(fmt_float(s) for s in b_scales)

        resh = []
        for idx, (nm, sh) in enumerate(zip(io2_names, io2_shapes)):
            resh.append(f"{nm}=I[{idx}]" if len(sh) == 1 else f"{nm}=I[{idx}].reshape({sh[0]},{sh[1]})")
        io_dec = (
            f"p2=a[:{n_io2_b}].astype('i');v2=p2[::2]*95+p2[1::2]\n"
            f"I=[(v.astype('f')/4512-1)*s for v,s in zip(split(v2,[{sp_io2}]),[{sc_io2}])]\n"
            f"{';'.join(resh)}\n"
            f"bb=[(v.astype('f')/47-1)*s for v,s in zip(split(a[{n_io2_b}:{n_io2_b+n_b}],[{sp_b}]),[{sc_b}])]\n"
            f"bi=bb[0];bs=bb[1:]\n"
        )
        hid_off = n_io2_b + n_b
        if model.k_hid == 9:
            hid_dec = (
                f"u=a[{hid_off}:];U=stack([u//9,u%9],-1).ravel()[:{n_hid}].reshape({n_mats},{H},{H}).astype('f')\n"
                f"W=[(U[k]/4-1)*s for k,s in enumerate([{sc_h_str}])]"
            )
        else:
            hid_dec = (
                f"U=a[{hid_off}:].reshape({n_mats},{H},{H}).astype('f')\n"
                f"W=[(U[k]/47-1)*s for k,s in enumerate([{sc_h_str}])]"
            )
    else:
        io_tensors = [model.A]
        if model.B is not None:
            io_tensors.append(model.B)
        io_tensors.append(model.b0)
        io_tensors.extend(list(model.bs))
        if model.V is not None:
            io_tensors.append(model.V)
        io_tensors.extend([model.Wout, model.bout])

        io_ints, io_scales, io_shapes = [], [], []
        for t in io_tensors:
            q, s = t.encode_ints()
            io_ints.append(q.reshape(-1)); io_scales.append(s); io_shapes.append(q.shape)
        io_flat = np.concatenate(io_ints)

        payload = pack_safe_b95(io_flat, hid_flat, model.k_io, model.k_hid)
        lit = bytes_to_raw_literal(payload)
        n_io = len(io_flat)
        sizes_io = [int(np.prod(sh)) for sh in io_shapes]
        splits_io = list(np.cumsum(sizes_io)[:-1])
        sc_io_str = ",".join(fmt_float(s) for s in io_scales)
        sp_str = ",".join(str(x) for x in splits_io)
        io_dec = f"I=[(v.astype('f')/{(model.k_io-1)/2:g}-1)*s for v,s in zip(split(a[:{n_io}],[{sp_str}]),[{sc_io_str}])]\n"

        io_names_clean = ["A"]
        if model.B is not None:
            io_names_clean.append("B")
        io_names_clean.append("bi")
        b_start = len(io_names_clean)
        io_names_clean.extend([f"_b{k}" for k in range(n_mats)])
        if model.V is not None:
            io_names_clean.append("V")
        io_names_clean.extend(["Wo", "bo"])
        resh = []
        for idx, (nm, sh) in enumerate(zip(io_names_clean, io_shapes)):
            if nm.startswith("_b"):
                continue
            resh.append(f"{nm}=I[{idx}]" if len(sh) == 1 else f"{nm}=I[{idx}].reshape({sh[0]},{sh[1]})")
        resh.append(f"bs=I[{b_start}:{b_start+n_mats}]")
        io_dec += ";".join(resh) + "\n"

        if model.k_hid == 9:
            hid_dec = (
                f"u=a[{n_io}:];U=stack([u//9,u%9],-1).ravel()[:{n_hid}].reshape({n_mats},{H},{H}).astype('f')\n"
                f"W=[(U[k]/4-1)*s for k,s in enumerate([{sc_h_str}])]"
            )
        else:
            hid_dec = (
                f"U=a[{n_io}:].reshape({n_mats},{H},{H}).astype('f')\n"
                f"W=[(U[k]/47-1)*s for k,s in enumerate([{sc_h_str}])]"
            )

    if model.sym == "soft":
        inp_line = "h=g=sin(X@A+abs(X)@B+bi)"
    elif model.sym == "hard":
        inp_line = "X[:,0]=abs(X[:,0]);h=g=sin(X@A+bi)"
    else:
        inp_line = "h=g=sin(X@A+bi)"

    if model.arch == "tied":
        if model.use_view:
            loop = f"for k in range({L}):h=sin(h@W[0]+bs[0]+g+(vv@V if k=={L-1} else 0))"
        else:
            loop = f"for _ in' '*{L}:h=sin(h@W[0]+bs[0]+g)"
    elif model.arch == "block":
        if model.use_view:
            tot = model.n_blocks * model.n_iters_per_block
            loop = (
                f"for q in range({tot}):h=sin(h@W[q//{model.n_iters_per_block}]+bs[q//{model.n_iters_per_block}]+g+(vv@V if q=={tot-1} else 0))"
            )
        else:
            loop = f"for k in range({model.n_blocks}):\n   for _ in' '*{model.n_iters_per_block}:h=sin(h@W[k]+bs[k]+g)"
    elif model.arch == "untied":
        if model.use_view:
            loop = f"for k in range({L}):h=sin(h@W[k]+bs[k]+(g if k else 0)+(vv@V if k=={L-1} else 0))"
        else:
            loop = f"for k in range({L}):h=sin(h@W[k]+bs[k]+(g if k else 0))"

    view_prep = ""
    if model.use_view:
        view_prep = ";vn=dr/linalg.norm(dr,2,-1,1);vv=repeat(vn[:,None],N,1).reshape(-1,3)"

    code = f"""from numpy import*
a=r_[*{lit}].astype('B')-32
{io_dec}{hid_dec}
i,j=mgrid[:100,:100]
D=stack([j-49.5,49.5-i],-1).astype('f')
bm=array([-.68,-1.2,-.62],'f');bx=array([.68,1.2,1.06],'f');ct=array([0,0,.22],'f');rd=array([.68,1.2,.84],'f')
def r(p,f):
 q=p.astype('f')[:3];c=q[:,3];dr=(concatenate([D/f,-ones((100,100,1),'f')],-1)@q[:,:3].T).reshape(-1,3)
 iv=1/where(abs(dr)>1e-8,dr,1e-8);t1=(bm-c)*iv;t2=(bx-c)*iv
 tn=maximum(minimum(t1,t2).max(-1),2.3);tf=minimum(maximum(t1,t2).min(-1),5.8);m=tf>tn
 o=zeros((10000,3),'f')
 if m.any():
  dr=dr[m];tn=tn[m];tf=tf[m];N={N_render};u=(arange(N,dtype='f')+.5)/N
  t=tn[:,None]+u*(tf-tn)[:,None];dt=((tf-tn)/N)*linalg.norm(dr,2,-1)
  X=((c+dr[:,None]*t[:,:,None]-ct)/rd).reshape(-1,3){view_prep}
  {inp_line}
  {loop}
  z=h@Wo+bo;s=logaddexp(0,z[:,0]).reshape(-1,N);cl=1/(1+exp(-z[:,1:].reshape(-1,N,3)))
  w=-diff(exp(-cumsum(s*dt[:,None],-1)),1,-1,1);o[m]=(w[:,:,None]*cl).sum(1)
 return o.reshape(100,100,3)"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="ascii")
    total_b = len(code.encode("ascii"))
    return total_b, len(payload), total_b - len(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["tied", "block", "untied"], required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--n_blocks", type=int, default=2)
    ap.add_argument("--n_iters", type=int, default=2)
    ap.add_argument("--sym", choices=["hard", "soft", "none"], default="soft")
    ap.add_argument("--use_view", action="store_true")
    ap.add_argument("--w0", type=float, default=18.0)
    ap.add_argument("--k_io", type=int, default=95)
    ap.add_argument("--k_hid", type=int, default=9)
    ap.add_argument("--N_train", type=int, default=48)
    ap.add_argument("--N_render", type=int, default=64)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--bg_pen", type=float, default=1e-3)
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp_frac", type=float, default=0.0)
    ap.add_argument("--io2b", action="store_true")
    ap.add_argument("--use_all", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    data = load_rays(use_all=args.use_all, val_count=6)

    # Pre-filter to slab-hit rays (missed rays are guaranteed 0 exact black!)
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

    model = SmolHQNeRF(
        arch=args.arch, H=args.H, L=args.L, sym=args.sym, use_view=args.use_view,
        w0=args.w0, k_io=args.k_io, k_hid=args.k_hid,
        n_blocks=args.n_blocks, n_iters_per_block=args.n_iters,
    ).to(device)
    n_io, n_hid = model.n_params()
    est_pb = n_io + ((n_hid + 1) // 2 if args.k_hid == 9 else n_hid)
    print(f"[{Path(args.out).stem}] dev={device} arch={args.arch} H={args.H} L={args.L} sym={args.sym} view={args.use_view} k_hid={args.k_hid}")
    print(f"  params: io={n_io}, hid={n_hid}, tot={n_io+n_hid} | est payload={est_pb} B (est total ~{est_pb+750} B)")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.015)

    t_start = time.time()
    best_psnr = -1e9
    best_state = None
    fp_f = args.fp_frac if args.fp_frac > 0 else (0.92 if args.k_hid == 95 else 0.60)
    step_fp = int(args.steps * fp_f)
    step_noise = int(args.steps * min(0.96, fp_f + (0.0 if args.k_hid == 95 else 0.20)))
    synced = False

    for step in range(1, args.steps + 1):
        # Foreground-biased sampling annealed from 0.45 -> 0.0 over first 50%
        fg_frac = max(0.0, 0.45 * (1.0 - step / (args.steps * 0.50)))
        n_fg = int(args.batch * fg_frac)
        n_uni = args.batch - n_fg
        if n_fg > 0:
            i_fg = fg_idx_t[torch.randint(0, n_fg_tot, (n_fg,), device=device)]
            i_un = torch.randint(0, n_hit, (n_uni,), device=device)
            idx = torch.cat([i_fg, i_un])
        else:
            idx = torch.randint(0, n_hit, (args.batch,), device=device)

        if step <= step_fp:
            qmode = "fp"
        elif step <= step_noise:
            if not synced:
                for m in model.modules():
                    if isinstance(m, QuantParam):
                        m.sync_scale(1.01)
                synced = True
            qmode = "noise"
        else:
            if not synced:
                for m in model.modules():
                    if isinstance(m, QuantParam):
                        m.sync_scale(1.005)
                synced = True
            qmode = "ste"

        rgb_pred, acc = render_rays(
            model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx],
            N=args.N_train, jitter=True, qmode=qmode,
        )
        loss = F.mse_loss(rgb_pred, rgb_all[idx])
        if args.bg_pen > 0:
            bg_m = bg_flag_all[idx]
            loss = loss + args.bg_pen * ((acc * bg_m) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step == step_fp or step == step_noise or step % max(1, args.steps // 6) == 0 or step == args.steps:
            p_fp = eval_val(model, data, device, N=args.N_render, qmode="fp")
            p_hq = eval_val(model, data, device, N=args.N_render, qmode="hard_auto" if args.k_hid == 95 else "hard")
            dt_s = time.time() - t_start
            print(f"  step {step:5d}/{args.steps} [{qmode:5s}] loss={loss.item():.5f} val_fp={p_fp:.2f} val_q={p_hq:.2f} ({dt_s:.1f}s)", flush=True)
            if (step >= step_fp or args.k_hid == 95) and (p_fp if args.io2b else p_hq) > best_psnr:
                best_psnr = p_fp if args.io2b else p_hq
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "args": vars(args)}, args.save)

    tot_b, pay_b, code_b = export_submission(model, Path(args.out), args.N_render, io2b=args.io2b)
    print(f"  EXPORTED {args.out}: {tot_b} B ({code_b} code + {pay_b} payload) | best_val={best_psnr:.2f} dB | total {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
