#!/usr/bin/env python3
"""Freeze-Hidden-Finetune-IO compression for SmolHQNeRF checkpoints.

1. Loads a trained FP checkpoint.
2. Searches optimal symmetric clip scale s in [0.55..1.00]*max|W| for each hidden matrix
   minimizing MSE on internal train-val views (94..99, strictly inside train_data.npz!).
3. Quantizes and FREEZES all hidden matrices Ws at k_hid in {20, 9, 95}.
4. Fine-tunes ONLY A, (B), b0, bs, (V), Wout, bout in float32 (zero STE instability!),
   which serialize nearly losslessly at io_mode=925 (3 B/2 w) or 9025 (2 B/w)!
5. Exports ultra-golfed printable-ASCII NumPy submission via golf_export.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_hq as T
import golf_export as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_hid", type=int, default=20, choices=[9, 20, 95])
    ap.add_argument("--io_mode", type=int, default=925, choices=[925, 9025])
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--N_train", type=int, default=64)
    ap.add_argument("--N_render", type=int, default=64)
    ap.add_argument("--f32", action="store_true")
    ap.add_argument("--f64", action="store_true")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ma = ck["args"]
    data = T.load_rays(use_all=True, val_count=6)

    model = T.SmolHQNeRF(
        arch=ma["arch"], H=ma["H"], L=ma["L"], sym=ma["sym"], use_view=ma.get("use_view", False),
        w0=ma["w0"], k_io=95, k_hid=args.k_hid,
        n_blocks=ma.get("n_blocks", 2), n_iters_per_block=ma.get("n_iters", 2),
    ).to(device)
    model.load_state_dict(ck["state"])

    p_init = T.eval_val(model, data, device, N=args.N_render, qmode="fp")
    print(f"[{Path(args.out).stem}] FP start val={p_init:.2f} dB | k_hid={args.k_hid} io={args.io_mode}")

    # Optimal clip scale search per hidden matrix (strictly on train_data.npz val views 94..99)
    chosen_scales = []
    for k, wp in enumerate(model.Ws):
        w_orig = wp.w.data.clone()
        wmax = float(w_orig.abs().max().item())
        best_s = wmax * 1.001
        best_p = -1e9
        for frac in [0.55, 0.65, 0.75, 0.85, 0.93, 1.001]:
            s = max(wmax * frac, 0.05)
            d = 2.0 * s / (args.k_hid - 1)
            wp.w.data = ((w_orig.clamp(-s, s) + s) / d).round().clamp(0, args.k_hid - 1) * d - s
            p = T.eval_val(model, data, device, N=args.N_render, qmode="fp")
            if p > best_p:
                best_p = p
                best_s = s
        d = 2.0 * best_s / (args.k_hid - 1)
        wp.w.data = ((w_orig.clamp(-best_s, best_s) + best_s) / d).round().clamp(0, args.k_hid - 1) * d - best_s
        wp.w.requires_grad_(False)
        wp.log_s.requires_grad_(False)
        chosen_scales.append(best_s)
        print(f"  quantized Ws.{k} frac={best_s/wmax:.2f} s={best_s:.4f} -> val={best_p:.2f} dB")

    # Fine-tune ONLY sensitive IO + biases in FP (zero STE!)
    trainable = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith(".log_s")]
    opt = torch.optim.Adam(trainable, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.025)

    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    rgb_all = torch.from_numpy(data["rgb"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    bg_flag_all = torch.from_numpy((~data["fg"][hit_idx]).astype(np.float32)).to(device)
    n_hit = len(hit_idx)

    best_val = T.eval_val(model, data, device, N=args.N_render, qmode="fp")
    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_hit, (512,), device=device)
        rgb_p, acc = T.render_rays(model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx], N=args.N_train, jitter=True, qmode="fp")
        loss = F.mse_loss(rgb_p, rgb_all[idx]) + 1e-3 * ((acc * bg_flag_all[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        if step % max(1, args.steps // 3) == 0 or step == args.steps:
            pv = T.eval_val(model, data, device, N=args.N_render, qmode="fp")
            print(f"  ft {step:4d}/{args.steps} loss={loss.item():.5f} val={pv:.2f} dB ({time.time()-t0:.1f}s)", flush=True)
            if pv > best_val:
                best_val = pv
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    use_f32 = True if args.f32 else (False if args.f64 else None)
    tot, pay, cb = G.export_golf(
        best_st, ma, Path(args.out),
        k_hid=args.k_hid, io_mode=args.io_mode, N_render=args.N_render,
        hid_scales_override=chosen_scales, use_f32=use_f32,
    )
    print(f"  EXPORTED {args.out}: {tot} B ({cb} code + {pay} payload) | best_val={best_val:.2f} dB")


if __name__ == "__main__":
    main()
