#!/usr/bin/env python3
"""Round 8 Track 1: 0-Byte GN-Aware Entropy-Constrained Rounding (EC-Round).

Tests Idea 2 directly on saved 88/12 baseline checkpoint `p0_base.pt`
(strictly data/train_data.npz, 88 train views only for GN curvature + polish;
12 held-out train views for validation PSNR).

Single-weight MSE perturbation model (validated in diag_r7_validate.py):
  dMSE_i(q) ~= H_gn[i] * (w_i - Delta_l * (q - mid))^2
  obj_i(q)   = dMSE_i(q) + (lam_bar / N_w) * (-log2 p(q))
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
sys.path.insert(0, str(ROOT / "experiments" / "r7_entropy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import codec_r8 as C8  # noqa: E402
import train_r6 as T6  # noqa: E402
import train_r7 as T7  # noqa: E402


def compute_gn_diag(
    model: T7.R7NeRF,
    data: dict,
    device: torch.device,
    n_batches: int = 240,
    bs: int = 512,
    seed: int = 42,
) -> tuple[list[np.ndarray], float]:
    """Random-probe Gauss-Newton diagonal H_gn for model.Ws strictly on training rays."""
    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    n_hit = len(hit_idx)

    # Accumulate in float64 on CPU for exactness (MPS lacks float64)
    h1 = [np.zeros(wq.w.shape, dtype=np.float64) for wq in model.Ws]
    h2 = [np.zeros(wq.w.shape, dtype=np.float64) for wq in model.Ws]

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for wq in model.Ws:
        wq.w.requires_grad_(True)

    rng = np.random.default_rng(seed)
    z_gen = torch.Generator(device=device).manual_seed(seed + 57)

    for bi in range(n_batches):
        idx = torch.tensor(rng.integers(0, n_hit, size=bs), dtype=torch.long, device=device)
        for wq in model.Ws:
            if wq.w.grad is not None:
                wq.w.grad.zero_()
        rgb_p, _ = T7.render_rays_r7(
            model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx],
            N=64, jitter=False, qmode="fp",
        )
        z = torch.randn(rgb_p.shape, generator=z_gen, device=device, dtype=rgb_p.dtype)
        ((rgb_p * z).sum() / float(bs * 3)).backward()
        target = h1 if bi < (n_batches // 2) else h2
        for li, wq in enumerate(model.Ws):
            g = wq.w.grad.detach().cpu().numpy().astype(np.float64)
            target[li] += (g * g) * float(bs * 3)

    for p in model.parameters():
        p.requires_grad_(True)

    h1 = [a / (n_batches // 2) for a in h1]
    h2 = [a / (n_batches - n_batches // 2) for a in h2]
    h_all = [0.5 * (a + b) for a, b in zip(h1, h2)]

    v1 = np.concatenate([a.ravel() for a in h1])
    v2 = np.concatenate([a.ravel() for a in h2])
    corr = float(np.corrcoef(np.log(v1 + 1e-30), np.log(v2 + 1e-30))[0, 1])
    return h_all, corr


def ec_round_weights(
    w_cont: list[np.ndarray],
    scales: list[float],
    levels: int,
    h_gn: list[np.ndarray],
    lam_bar: float,
    em_iters: int = 2,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run EM entropy-constrained rounding returning (q_syms_list, w_deq_list)."""
    mid = (levels - 1) // 2
    half = float(mid)
    n_w = sum(w.size for w in w_cont)
    lam_per_w = lam_bar / float(n_w)

    q_list = [
        np.clip(np.round((np.clip(w, -s, s) / s + 1.0) * half), 0, levels - 1).astype(np.int64)
        for w, s in zip(w_cont, scales)
    ]
    if lam_bar <= 0.0:
        w_deq = [((q.astype(np.float64) / half - 1.0) * s).astype(np.float32) for q, s in zip(q_list, scales)]
        return q_list, w_deq

    for _ in range(em_iters):
        flat = np.concatenate([q.ravel() for q in q_list])
        cnt = np.bincount(flat, minlength=levels).astype(np.float64) + 1.0
        p = cnt / cnt.sum()
        bits = -np.log2(p)  # (levels,)

        new_qs = []
        for w, s, h in zip(w_cont, scales, h_gn):
            wf = w.astype(np.float64)
            hf = h.astype(np.float64)
            delta = float(s) / half
            near = np.clip(np.round((np.clip(wf, -s, s) / s + 1.0) * half), 0, levels - 1).astype(np.int64)
            cands = [
                near,
                np.clip(near - 1, 0, levels - 1),
                np.clip(near + 1, 0, levels - 1),
                np.full_like(near, mid),
            ]
            best_q = near.copy()
            best_obj = np.full(wf.shape, np.inf, dtype=np.float64)
            for cq in cands:
                wq = (cq.astype(np.float64) - half) * delta
                dist = hf * (wf - wq) ** 2
                rate = lam_per_w * bits[cq]
                obj = dist + rate
                mask = obj < best_obj
                best_obj[mask] = obj[mask]
                best_q[mask] = cq[mask]
            new_qs.append(best_q)
        q_list = new_qs

    w_deq = [((q.astype(np.float64) / half - 1.0) * s).astype(np.float32) for q, s in zip(q_list, scales)]
    return q_list, w_deq


def polish_frozen_ws(
    model: T7.R7NeRF,
    w_deq: list[np.ndarray],
    scales: list[float],
    data: dict,
    device: torch.device,
    steps: int = 1500,
    lr: float = 1e-3,
    batch: int = 512,
    bg_pen: float = 1e-3,
    seed: int = 0,
) -> float:
    """Freeze Ws at exact quantized values w_deq and polish I/O, biases, and log_beta."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for wq, wd, sc in zip(model.Ws, w_deq, scales):
            wq.w.copy_(torch.from_numpy(wd).to(device))
            wq.scale.fill_(float(sc))
            wq.fixed_scale.fill_(True)
            wq.w.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    rgb_all = torch.from_numpy(data["rgb"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    bg_flag_all = torch.from_numpy((~data["fg"][hit_idx]).astype(np.float32)).to(device)
    n_hit = len(hit_idx)

    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n_hit, (batch,), device=device)
        rgb_p, acc = T7.render_rays_r7(
            model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx],
            N=64, jitter=True, qmode="hard",
        )
        loss = F.mse_loss(rgb_p, rgb_all[idx])
        if bg_pen > 0:
            loss = loss + bg_pen * ((acc * bg_flag_all[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

    model.eval()
    for wq in model.Ws:
        wq.w.requires_grad_(True)
    return T7.eval_val_r7(model, data, device, N=64, qmode="hard")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "experiments" / "r7_entropy" / "probes" / "p0_base.pt"))
    ap.add_argument("--val_count", type=int, default=12)
    ap.add_argument("--gn_batches", type=int, default=240)
    ap.add_argument("--polish_steps", type=int, default=1500)
    ap.add_argument("--use_best_q", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = T6.get_device()
    data = T6.load_rays(use_all=False, val_count=args.val_count)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    st = ck["state"] if (args.use_best_q or "final_ema_state" not in ck) else ck["final_ema_state"]
    a = ck["args"]
    H = int(a["H"])
    L = int(a["L"])
    k_layers = [int(x) for x in a["k_layers"]]
    assert all(k == k_layers[0] for k in k_layers), "EC-Round expects uniform k_layers"
    levels = k_layers[0]

    model = T7.R7NeRF(
        H=H, L=L, k_layers=k_layers, k_io=int(a.get("k_io", 9025)),
        w0=float(a.get("w0", 20.0)), view_mode=a.get("view_mode", "full"),
        split_view=bool(a.get("split_view", False)),
    ).to(device)
    model.load_state_dict(st)

    # Save baseline continuous Ws & frozen scales
    w_cont = [wq.w.detach().cpu().numpy().copy() for wq in model.Ws]
    scales = [float(wq.scale.item()) for wq in model.Ws]
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    p_fp = T7.eval_val_r7(model, data, device, N=64, qmode="fp")
    p_q0 = T7.eval_val_r7(model, data, device, N=64, qmode="hard")
    print(f"Loaded {args.ckpt} (H={H} L={L} k={levels}): fp={p_fp:.3f} dB | q={p_q0:.3f} dB", flush=True)
    print(f"Computing GN curvature diagonal ({args.gn_batches}x512 train rays, strictly 88 views)...", flush=True)
    h_gn, gn_corr = compute_gn_diag(model, data, device, n_batches=args.gn_batches, bs=512)
    print(f"  GN done in {time.time()-t0:.1f}s | split-half log corr = {gn_corr:.4f}", flush=True)

    lams = [0.0, 3e-6, 1e-5, 3e-5, 8e-5, 2e-4, 5e-4]
    print(
        f"\n{'lam_bar':>9s} | {'val_q':>7s} | {'d_psnr':>7s} | {'zeros%':>6s} | "
        f"{'H(b/w)':>6s} | {'r96_B':>6s} | {'savedB':>6s} | {'boost':>6s} | {'pol_q':>7s} | codec"
    )
    print("-" * 108)

    base_bytes = None
    best_results = []
    for lam in lams:
        model.load_state_dict(base_state)
        q_list, w_deq = ec_round_weights(w_cont, scales, levels, h_gn, lam_bar=lam, em_iters=2)
        with torch.no_grad():
            for wq, wd in zip(model.Ws, w_deq):
                wq.w.copy_(torch.from_numpy(wd).to(device))
        val_q = T7.eval_val_r7(model, data, device, N=64, qmode="hard")
        syms = np.concatenate([q.ravel() for q in q_list])
        enc = C8.encode_best_r8(syms, levels, base=96, allow_spike=True)
        if base_bytes is None:
            base_bytes = enc["score"]
        saved = base_bytes - enc["score"]
        d_psnr = val_q - p_q0

        pol_s = "   -   "
        pol_q = val_q
        if lam > 0 and saved >= 300 and d_psnr > -0.8:
            model.load_state_dict(base_state)
            pol_q = polish_frozen_ws(model, w_deq, scales, data, device, steps=args.polish_steps)
            pol_s = f"{pol_q:7.3f}"

        print(
            f"{lam:9.1e} | {val_q:7.3f} | {d_psnr:+7.3f} | {enc['zero_pct']:6.1f} | "
            f"{enc['H_bits']:6.3f} | {enc['score']:6d} | {saved:+6d} | {enc['boost']:6d} | "
            f"{pol_s} | {enc['dist']} t={enc['tau']}",
            flush=True,
        )
        best_results.append((lam, val_q, pol_q, enc["score"], saved, enc["H_bits"], enc["zero_pct"], enc))

    print(f"\nDone in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
