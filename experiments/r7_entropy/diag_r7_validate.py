#!/usr/bin/env python3
"""Round 7 Step 1 Validation Diagnostic (strictly data/train_data.npz, zero test access).

Checks four things on r6_subpng.py (L=3, H=50) and r6_studio.py (L=4, H=85):
1. Direct uniform +-Delta/2 quantization noise injection per layer (10 MC trials, 120x512 train rays).
2. Random-probe Gauss-Newton curvature diagonal H_GN (240x512 rays, split-half tracked):
   computes optimal relative step multipliers m_l = sqrt(GM(D)/D_l) and G_layer = 0.5*log2(AM/GM).
3. Singular value spectra of hidden weight matrices W[0..L-1]: effective rank & energy at rank H/2.
4. Exact rANS95 integer-boundary margin for floor(4000 * exp(-0.5*(u/tau)^2)) + 1.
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
sys.path.insert(0, str(ROOT / "experiments" / "r6_finale"))
import eval as E  # noqa: E402
from diag_fisher import forward_neus_torch, parse_scales_and_beta  # noqa: E402


def check_rans_margin(levels: int, tau: float) -> tuple[float, int, float]:
    u = np.linspace(-1.0, 1.0, levels, dtype=np.float64)
    w = 4000.0 * np.exp(-0.5 * (u / tau) ** 2)
    best_m = 1.0
    best_j = -1
    best_v = 0.0
    for j, val in enumerate(w):
        if abs(u[j]) < 1e-15:
            continue
        frac = val - math.floor(val)
        m = min(frac, 1.0 - frac)
        if m < best_m:
            best_m, best_j, best_v = m, j, float(val)
    return best_m, best_j, best_v


def analyze_model(fname: str, images: np.ndarray, poses: np.ndarray, focal: float, device: torch.device):
    path = ROOT / "submissions" / fname
    raw, src = E.audit_source(path)
    fn = E.load_renderer(src, path)
    ns = fn.__globals__
    scales, beta_half = parse_scales_and_beta(src)
    m_tau = re.search(r"/([0-9.]+)\)\*\*2", src)
    assert m_tau, f"Could not parse tau in {fname}"
    tau = float(m_tau.group(1))

    W_np = np.asarray(ns["W"], dtype=np.float32)
    I_np = np.asarray(ns["I"], dtype=np.float32)
    B_np = np.asarray(ns["B"], dtype=np.float32)
    D_np = np.asarray(ns["D"], dtype=np.float32)
    b_np = np.asarray(ns["b"], dtype=np.float32)
    L, H, _ = W_np.shape

    D_t = torch.tensor(D_np, device=device)
    b_t = torch.tensor(b_np, device=device)
    I_t = torch.tensor(I_np, device=device)
    B_t = torch.tensor(B_np, device=device)
    W_t = torch.tensor(W_np, device=device, requires_grad=True)
    poses_t = torch.tensor(poses, dtype=torch.float32, device=device)
    imgs_t = torch.tensor(images.reshape(len(images), 10000, 3), dtype=torch.float32, device=device)

    # Exact forward parity check against NumPy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.asarray(fn(poses[0], float(focal)), dtype=np.float32)
    with torch.no_grad():
        pred0 = forward_neus_torch(D_t, b_t, I_t, W_t, B_t, poses_t[0], float(focal), beta_half).cpu().numpy().reshape(100, 100, 3)
    max_err = float(np.abs(pred0 - ref).max())
    assert max_err < 1e-4, f"Parity error {max_err}"

    # 1. Fixed ray pool for direct +-Delta/2 uniform quantization noise injection
    rng = np.random.default_rng(123)
    n_pool = 48
    pool_bs = 512
    pool_v = rng.integers(0, len(images), size=n_pool)
    pool_r = [torch.tensor(rng.integers(0, 10000, size=pool_bs), dtype=torch.long, device=device) for _ in range(n_pool)]

    with torch.no_grad():
        base_mse = 0.0
        for vi, ri in zip(pool_v, pool_r):
            p = forward_neus_torch(D_t, b_t, I_t, W_t, B_t, poses_t[vi], float(focal), beta_half, ri)
            base_mse += float(torch.mean((p - imgs_t[vi, ri]) ** 2).item())
        base_mse /= n_pool

    n_mc = 10
    dmse_layers = []
    gen = torch.Generator(device=device).manual_seed(7)
    with torch.no_grad():
        for li in range(L):
            delta = scales[li] / 24.0
            acc = 0.0
            for _ in range(n_mc):
                Wp = W_t.detach().clone()
                noise = (torch.rand((H, H), generator=gen, device=device, dtype=torch.float32) - 0.5) * delta
                Wp[li].add_(noise)
                m = 0.0
                for vi, ri in zip(pool_v, pool_r):
                    p = forward_neus_torch(D_t, b_t, I_t, Wp, B_t, poses_t[vi], float(focal), beta_half, ri)
                    m += float(torch.mean((p - imgs_t[vi, ri]) ** 2).item())
                acc += (m / n_pool) - base_mse
            dmse_layers.append(acc / n_mc)

    # 2. Random-probe Gauss-Newton curvature diagonal H_GN (exact unbiased E[(J^T z)^2] / (3 * B))
    n_gn = 240
    bs_gn = 512
    h1 = np.zeros(W_np.shape, dtype=np.float64)
    h2 = np.zeros(W_np.shape, dtype=np.float64)
    rng_gn = np.random.default_rng(42)
    z_gen = torch.Generator(device=device).manual_seed(99)
    for bi in range(n_gn):
        vi = int(rng_gn.integers(0, len(images)))
        ri = torch.tensor(rng_gn.integers(0, 10000, size=bs_gn), dtype=torch.long, device=device)
        if W_t.grad is not None:
            W_t.grad.zero_()
        pred = forward_neus_torch(D_t, b_t, I_t, W_t, B_t, poses_t[vi], float(focal), beta_half, ri)
        z = torch.randn(pred.shape, generator=z_gen, device=device, dtype=pred.dtype)
        ((pred * z).sum() / float(bs_gn * 3)).backward()
        g_np = W_t.grad.detach().cpu().numpy().astype(np.float64)
        # Scale so H_i estimates per-weight d^2 MSE / dW_i^2 = E_ray[(d pred / dW_i)^2]
        g2 = (g_np * g_np) * float(bs_gn * 3)
        if bi < n_gn // 2:
            h1 += g2
        else:
            h2 += g2
    h1 /= (n_gn // 2)
    h2 /= (n_gn // 2)
    h_all = 0.5 * (h1 + h2)

    eps = 1e-30
    l1, l2 = np.log(h1.ravel() + eps), np.log(h2.ravel() + eps)
    gn_corr = float(np.corrcoef(l1, l2)[0, 1])
    gn_vsig = float(np.cov(l1, l2)[0, 1])
    D_gn = np.array([float(h_all[li].mean()) * (scales[li] / 24.0) ** 2 for li in range(L)])
    gm_gn = float(np.exp(np.mean(np.log(D_gn))))
    am_gn = float(np.mean(D_gn))
    m_gn = np.sqrt(gm_gn / D_gn)
    g_layer_gn = 0.5 * math.log2(am_gn / gm_gn)
    k_opt_gn = [int(round(49.0 / ml)) for ml in m_gn]
    k_half_gn = [int(round(49.0 / math.sqrt(ml))) for ml in m_gn]

    # Exact total GN-weighted allocation gain vs deployed steps
    d_full_gn = np.concatenate([h_all[li].ravel() * (scales[li] / 24.0) ** 2 for li in range(L)])
    g_total_deployed_gn = float(0.5 * (np.log2(d_full_gn.mean() + eps) - np.mean(np.log2(d_full_gn + eps))))
    # Also from direct noise dMSE_l (empirical!):
    dmse_arr = np.maximum(np.array(dmse_layers, dtype=np.float64), 1e-18)
    gm_dm = float(np.exp(np.mean(np.log(dmse_arr))))
    am_dm = float(np.mean(dmse_arr))
    m_dm = np.sqrt(gm_dm / dmse_arr)
    g_layer_dm = 0.5 * math.log2(am_dm / gm_dm)
    k_half_dm = [int(round(49.0 / math.sqrt(ml))) for ml in m_dm]

    # 3. Singular value spectra of W[0..L-1]
    sv_rows = []
    for li in range(L):
        svals = np.linalg.svd(W_np[li], compute_uv=False).astype(np.float64)
        p_sv = svals / svals.sum()
        eff_rank = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-30))))
        e_half = float(np.sum(svals[: H // 2] ** 2) / np.sum(svals ** 2))
        sv_rows.append((li, eff_rank, e_half * 100.0, float(svals[0] / svals[-1])))

    # 4. Exact rANS95 integer-boundary margin
    min_m, min_j, min_v = check_rans_margin(49, tau)

    print(f"\n=== {fname} ({len(raw):,} B | L={L}, H={H}, tau={tau}) ===")
    print(f"  parity={max_err:.6f} | base_train_MSE={base_mse:.6e} ({-10*math.log10(base_mse):.2f} dB)")
    print(f"  rANS95 integer-boundary margin: min_margin={min_m:.6f} at bin {min_j} (4000*w={min_v:.6f})")
    print(f"  Direct +-Delta/2 noise injection ({n_mc} MC x {n_pool}x{pool_bs} rays):")
    print(f"    dMSE_l = {[f'{x:.3e}' for x in dmse_layers]} | max/min = {dmse_arr.max()/dmse_arr.min():.2f}x")
    print(f"    G_layer (dMSE) = {g_layer_dm:.3f} b/w | halfway K = {k_half_dm}")
    print(f"  Random-probe Gauss-Newton diagonal ({n_gn}x{bs_gn} rays, corr={gn_corr:.4f}, Cov_ln={gn_vsig:.3f}):")
    print(f"    D_gn = {[f'{x:.3e}' for x in D_gn]} | max/min = {D_gn.max()/D_gn.min():.2f}x")
    print(f"    optimal step mult m_l = {[f'{x:.3f}' for x in m_gn]}")
    print(f"    full-opt K = {k_opt_gn} | halfway K = {k_half_gn}")
    print(f"    G_layer (GN) = {g_layer_gn:.3f} b/w | G_total_vs_deployed (GN) = {g_total_deployed_gn:.3f} b/w")
    print(f"    GN per-layer details:")
    for li in range(L):
        print(f"      L{li}: scale={scales[li]:.4f}  H_mean={h_all[li].mean():.3e}  H*Delta^2={D_gn[li]:.3e}  dMSE={dmse_layers[li]:.3e}  dMSE/(H*D^2/12)={dmse_layers[li]/max(D_gn[li]/12.0,1e-30):.2f}")
    print(f"  SVD spectra of W[0..{L-1}] (H={H}):")
    for li, er, eh, cond in sv_rows:
        print(f"      L{li}: eff_rank={er:.1f}/{H} ({er/H*100:.0f}%)  energy@H/2={eh:.1f}%  cond={cond:.1f}")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device} (strictly data/train_data.npz)")
    z = np.load(ROOT / "data" / "train_data.npz")
    images = z["images"].astype(np.float32)
    poses = z["poses"].astype(np.float32)
    focal = float(z["focal"])
    for fn in ["r6_subpng.py", "r6_studio.py"]:
        analyze_model(fn, images, poses, focal, device)


if __name__ == "__main__":
    main()
