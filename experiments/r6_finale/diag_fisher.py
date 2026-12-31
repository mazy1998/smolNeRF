#!/usr/bin/env python3
"""Step 0 diagonal Fisher sensitivity diagnostic for r6_studio.py & r6_subpng.py.

Strictly uses data/train_data.npz (views 0..99). Zero test-set access.
Verifies exact forward-pass parity against the submitted NumPy renderer (< 1e-4),
computes split-half noise-corrected Var(ln F_i) across all hidden weights,
per-layer quantization distortion balance mean(F_l) * Delta_l^2,
per-layer conditional entropy gap H(S) - H(S | layer), and zero fractions.
"""

from __future__ import annotations

import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import eval as E  # noqa: E402


def parse_scales_and_beta(src: str) -> tuple[list[float], float]:
    m_sc = re.search(r"repeat\(\[([^\]]+)\],\s*\d+\)", src)
    assert m_sc, "Could not parse per-layer hidden scales"
    scales = [float(x.strip()) for x in m_sc.group(1).split(",")]
    m_b = re.search(r"tanh\(([0-9.eE+-]+)\*", src)
    assert m_b, "Could not parse beta_half"
    return scales, float(m_b.group(1))


def forward_neus_torch(
    D: torch.Tensor,
    b_box: torch.Tensor,
    I: torch.Tensor,
    W: torch.Tensor,
    B: torch.Tensor,
    pose: torch.Tensor,
    focal: float,
    beta_half: float,
    ray_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    L, n_h, _ = W.shape
    R = pose[:3, :3].T  # (3, 3) matching *R, c = p[:3].T -> R = [r0, r1, r2] rows
    c = pose[:3, 3]
    Dp = D if ray_idx is None else D[ray_idx]
    d_cam = torch.cat([Dp / focal, torch.full((Dp.shape[0], 1), -1.0, dtype=Dp.dtype, device=Dp.device)], dim=-1)
    d = d_cam @ R
    # Avoid division by exact zero while preserving forward values
    d_safe = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
    tbox = (b_box[:, None, :] - c[None, None, :]) / d_safe[None, :, :]
    t_near = tbox.min(dim=0).values.max(dim=-1).values.clamp(2.3, 5.8)
    t_far = tbox.max(dim=0).values.min(dim=-1).values.clamp_min(t_near).clamp_max(5.8)

    V = (d / torch.linalg.norm(d, dim=-1, keepdim=True)) @ B[L + 3 : L + 6]
    W0 = I[: 3 * n_h].reshape(3, n_h)
    b0 = I[3 * n_h : 4 * n_h]
    ws = I[4 * n_h : 5 * n_h]
    bs = I[5 * n_h]
    wr = B[L : L + 3].T
    br = I[5 * n_h + 1 : 5 * n_h + 4]

    ks = torch.arange(63.5, 0.0, -1.0, dtype=D.dtype, device=D.device) / 64.0
    o = torch.zeros((Dp.shape[0], 3), dtype=D.dtype, device=D.device)
    u = torch.full((Dp.shape[0],), 2.00002, dtype=D.dtype, device=D.device)
    for k in ks:
        t = t_near + (t_far - t_near) * k
        X = c[None, :] + d * t[:, None]
        g = torch.sin(X @ W0 + b0)
        h = g
        for li in range(L):
            inp = h @ W[li] + B[li]
            if li > 0:
                inp = inp + g
            if li == L - 1:
                inp = inp + V
            h = torch.sin(inp)
        v = torch.tanh(beta_half * (h @ ws + bs)) + 1.00002
        E_k = torch.minimum(torch.ones_like(u), u / v).unsqueeze(-1)
        u = v
        rgb = torch.sigmoid(h @ wr + br)
        o = o * E_k + (1.0 - E_k) * rgb
    return o


def entropy_bits(symbols: np.ndarray, n_bins: int = 49) -> float:
    cnt = np.bincount(symbols.ravel(), minlength=n_bins).astype(np.float64)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-np.sum(p * np.log2(p)))


def analyze_model(fname: str, images: np.ndarray, poses: np.ndarray, focal: float, device: torch.device):
    path = ROOT / "submissions" / fname
    raw, src = E.audit_source(path)
    assert "abs(" not in src.lower(), f"abs() found in {fname}"
    fn = E.load_renderer(src, path)
    ns = fn.__globals__
    scales, beta_half = parse_scales_and_beta(src)

    W_np = np.asarray(ns["W"], dtype=np.float32)
    I_np = np.asarray(ns["I"], dtype=np.float32)
    B_np = np.asarray(ns["B"], dtype=np.float32)
    D_np = np.asarray(ns["D"], dtype=np.float32)
    b_np = np.asarray(ns["b"], dtype=np.float32)
    S_np = np.asarray(ns["S"], dtype=np.int64).reshape(W_np.shape)
    F_prior = np.asarray(ns["F"], dtype=np.float64)
    L, H, _ = W_np.shape

    # 1. Exact parity check against submitted NumPy renderer on train view 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.asarray(fn(poses[0], float(focal)), dtype=np.float32)
    D_t = torch.tensor(D_np, device=device)
    b_t = torch.tensor(b_np, device=device)
    I_t = torch.tensor(I_np, device=device)
    B_t = torch.tensor(B_np, device=device)
    W_t = torch.tensor(W_np, device=device, requires_grad=True)
    with torch.no_grad():
        pred0 = forward_neus_torch(
            D_t, b_t, I_t, W_t, B_t,
            torch.tensor(poses[0], dtype=torch.float32, device=device),
            float(focal), beta_half,
        ).cpu().numpy().reshape(100, 100, 3)
    max_err = float(np.abs(pred0 - ref).max())
    assert max_err < 1e-4, f"Parity failure on {fname}: max_err={max_err}"

    # 2. Diagonal Fisher over 240 batches of 512 random train rays (split-half tracked!)
    rng = np.random.default_rng(42)
    n_batches = 240
    batch_sz = 512
    f_h1 = np.zeros(W_np.shape, dtype=np.float64)
    f_h2 = np.zeros(W_np.shape, dtype=np.float64)
    mse_acc = 0.0
    poses_t = torch.tensor(poses, dtype=torch.float32, device=device)
    imgs_t = torch.tensor(images.reshape(len(images), 10000, 3), dtype=torch.float32, device=device)

    for bi in range(n_batches):
        vi = int(rng.integers(0, len(images)))
        ri_np = rng.integers(0, 10000, size=batch_sz)
        ri_t = torch.tensor(ri_np, dtype=torch.long, device=device)
        if W_t.grad is not None:
            W_t.grad.zero_()
        pred = forward_neus_torch(D_t, b_t, I_t, W_t, B_t, poses_t[vi], float(focal), beta_half, ri_t)
        loss = torch.mean((pred - imgs_t[vi, ri_t]) ** 2)
        loss.backward()
        g_np = W_t.grad.detach().cpu().numpy().astype(np.float64)
        g2 = g_np * g_np
        if bi < n_batches // 2:
            f_h1 += g2
        else:
            f_h2 += g2
        mse_acc += float(loss.item())

    f_h1 /= (n_batches // 2)
    f_h2 /= (n_batches // 2)
    f_all = 0.5 * (f_h1 + f_h2)
    train_psnr = -10.0 * math.log10(mse_acc / n_batches)

    # Split-half noise-corrected variance of ln(F_i)
    eps = 1e-30
    l1 = np.log(f_h1.ravel() + eps)
    l2 = np.log(f_h2.ravel() + eps)
    la = np.log(f_all.ravel() + eps)
    v_raw = float(np.var(la))
    v_sig = float(np.cov(l1, l2)[0, 1])
    corr = float(np.corrcoef(l1, l2)[0, 1])
    # Also report strictly non-tiny sensitivities (> 1e-16) and within-layer stats
    p_prior = F_prior / F_prior.sum()
    H_global = entropy_bits(S_np)
    H_coded = float(-np.sum(np.bincount(S_np.ravel(), minlength=49) * np.log2(p_prior)) / S_np.size)
    zero_frac = float((S_np == 24).mean())

    # Within-layer variance (controlling for layer scale differences)
    v_within = []
    layer_rows = []
    h_cond_sum = 0.0
    for li in range(L):
        fl = f_all[li]
        l1l, l2l = np.log(f_h1[li].ravel() + eps), np.log(f_h2[li].ravel() + eps)
        vl_sig = float(np.cov(l1l, l2l)[0, 1])
        v_within.append(vl_sig)
        sc = scales[li]
        delta = sc / 24.0
        f_mean = float(fl.mean())
        dist = f_mean * (delta ** 2)
        hl = entropy_bits(S_np[li])
        h_cond_sum += hl
        zl = float((S_np[li] == 24).mean())
        layer_rows.append((li, sc, delta, f_mean, dist, hl, zl, vl_sig))
    dists = [r[4] for r in layer_rows]
    dist_ratio = max(dists) / max(min(dists), 1e-30)
    H_cond = h_cond_sum / L
    # Also measure adjacent-element (row/col) correlation of |S| as sanity check for spatial context
    row_corrs, col_corrs = [], []
    for li in range(L):
        Sl = S_np[li].astype(np.float64) - 24.0
        row_corrs.append(float(np.corrcoef(Sl[:, :-1].ravel(), Sl[:, 1:].ravel())[0, 1]))
        col_corrs.append(float(np.corrcoef(Sl[:-1, :].ravel(), Sl[1:, :].ravel())[0, 1]))

    # Note: 0.36 * v_sig is Opus's theoretical bit-allocation estimate (var(ln sqrt(F)) = v/4 -> 0.5*log2(e)*v_sqrt = 0.36*v_std^2;
    # wait: Opus defined v = Var(ln F) or Var(ln sensitivity): report BOTH v_sig and 0.36 * v_sig AND 0.5/ln(2)*v_sig/4 = 0.18*v_sig clearly!)
    # Check: if sensitivity s_i = sqrt(F_i) (or F_i), Var(ln F_i) = 4 Var(ln sqrt(F_i)). Under high-rate optimal bit allocation
    # delta_i propto F_i^{-1/2}, bit saving over uniform step is 0.5 * E[log2(mean(F) / F_i)] = (1/(2 ln 2)) * [ln E[F] - E[ln F]]!
    # Exact high-rate formula (no Gaussian approximation needed!):
    exact_alloc_gain = float(0.5 * (np.log2(f_all.mean() + eps) - np.mean(np.log2(f_all + eps))))
    # Also compute using split-half robust log-variance approximation 0.36 * v_sig (if s = F) vs exact Gaussian E[ln F] = ln E[F] - v/2 => gain = v / (4 ln 2) = 0.3607 * v!
    approx_gauss_gain = 0.36067 * v_sig

    print(f"\n=== {fname} ({len(raw):,} B | L={L}, H={H}, n_hid={W_np.size:,}) ===")
    print(f"  parity max_err = {max_err:.6f}  |  train_PSNR ({n_batches}x{batch_sz} rays) = {train_psnr:.2f} dB")
    print(f"  split-half corr(ln F_1, ln F_2) = {corr:.4f}")
    print(f"  Var(ln F) raw = {v_raw:.3f}  |  signal Cov(ln F_1, ln F_2) = {v_sig:.3f}  |  mean within-layer v_sig = {np.mean(v_within):.3f}")
    print(f"  theoretical per-weight alloc gain:")
    print(f"    Gaussian formula (0.361 * v_sig)           = {approx_gauss_gain:.3f} b/w")
    print(f"    Exact empirical 0.5*(log2 E[F] - E[log2 F]) = {exact_alloc_gain:.3f} b/w")
    print(f"  marginal H(S) = {H_global:.3f} b/w | coded = {H_coded:.3f} b/w | H(S|layer) = {H_cond:.3f} b/w (gap = {H_global - H_cond:.3f} b/w)")
    print(f"  zero fraction (S==24) = {zero_frac*100:.2f}% | row_corr = {np.mean(row_corrs):+.4f} | col_corr = {np.mean(col_corrs):+.4f}")
    print(f"  per-layer distortion balance (max/min mean(F_l)*Delta_l^2 = {dist_ratio:.2f}x):")
    for li, sc, delta, fm, dist, hl, zl, vls in layer_rows:
        print(f"    L{li}: scale={sc:.4f}  Delta={delta:.5f}  mean(F)={fm:.3e}  F*Delta^2={dist:.3e}  H={hl:.3f}  zero={zl*100:.2f}%  v_sig={vls:.3f}")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}  (strictly data/train_data.npz, zero test access)")
    z = np.load(ROOT / "data" / "train_data.npz")
    images = z["images"].astype(np.float32)
    poses = z["poses"].astype(np.float32)
    focal = float(z["focal"])
    print(f"Loaded train_data.npz: {images.shape}, focal={focal:.6f}")

    for fn in ["r6_subpng.py", "r6_studio.py"]:
        analyze_model(fn, images, poses, focal, device)


if __name__ == "__main__":
    main()
