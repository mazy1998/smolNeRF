#!/usr/bin/env python3
"""Clean, rock-solid final trainer + QAT + discrete polish + ultra-golfed emitter
for zero-reshape Weight-Tied Recurrent SIRENs (full or sym Wh).
"""
import argparse
import math
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_nerf import load_data, precompute_rays, CAM_R
from train_rec import init_rec, forward_rec, render_eval, psnr_stats, get_rec_param_count, polish_discrete
from train_qat_golf import ste_quant_vec
from emit_rec_best import emit_rec_golf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=int, default=12)
    p.add_argument("--L", type=int, default=6)
    p.add_argument("--wh_mode", default="full")
    p.add_argument("--R", type=int, default=4)
    p.add_argument("--w0", type=float, default=3.0)
    p.add_argument("--sym", default="abs")
    p.add_argument("--sun", default="scalar")
    p.add_argument("--near", type=float, default=2.8)
    p.add_argument("--far", type=float, default=5.4)
    p.add_argument("--N", type=int, default=28)
    p.add_argument("--quant", default="q92")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--qat_start", type=int, default=8000)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--lr_s", type=float, default=1e-4)
    p.add_argument("--batch_rays", type=int, default=1024)
    p.add_argument("--polish", type=int, default=1)
    p.add_argument("--val_split", type=int, default=10)
    p.add_argument("--use_all", action="store_true")
    p.add_argument("--eval_every", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--save", default="")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    tr_imgs, tr_poses, va_imgs, va_poses, focal = load_data(args.val_split, args.use_all)
    tr_ro, tr_rd = precompute_rays(tr_poses, focal, device)
    va_ro, va_rd = precompute_rays(va_poses, focal, device)
    tr_gt = torch.from_numpy(tr_imgs).to(device)
    va_gt = torch.from_numpy(va_imgs).to(device)

    a = nn.Parameter(init_rec(args.H, args.L, args.w0, args.wh_mode, args.R, args.sym, device))
    sun_w = nn.Parameter(torch.tensor([0.21, -0.16, 0.30], device=device) if args.sun == "scalar" else torch.zeros(3, device=device))
    s_param = nn.Parameter(torch.tensor(2.5, device=device))
    P = a.numel()

    opt = torch.optim.Adam([
        {"params": [a], "lr": args.lr},
        {"params": [sun_w], "lr": args.lr * 0.3},
        {"params": [s_param], "lr": args.lr_s},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)

    V = tr_gt.shape[0]
    B = args.batch_rays
    ro_flat = tr_ro[:, None, None, :].expand(V, 100, 100, 3).reshape(-1, 3)
    rd_flat = tr_rd.reshape(-1, 3)
    gt_flat = tr_gt.reshape(-1, 3)
    M_rays = ro_flat.shape[0]
    t_lin = torch.linspace(args.near, args.far, args.N, device=device)
    dt = (args.far - args.near) / (args.N - 1)

    best_p = -1.0
    best_pack = None
    t0 = time.time()

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, M_rays, (B,), device=device)
        ro_b = ro_flat[idx]
        rd_b = rd_flat[idx]
        gt_b = gt_flat[idx]
        t_j = t_lin[None, :] + (torch.rand(B, args.N, device=device) - 0.5) * dt
        pts = ro_b[:, None, :] + t_j[:, :, None] * rd_b[:, None, :]

        if args.quant != "fp32" and step >= args.qat_start:
            if step == args.qat_start:
                with torch.no_grad():
                    s_param.fill_(float(a.abs().max().clamp(min=0.8)) * 0.90)
            a_q, _ = ste_quant_vec(a, s_param, args.quant, None)
        else:
            a_q = a

        pred = forward_rec(a_q, sun_w, pts, ro_b, args.H, args.L, args.wh_mode, args.R, args.sym, args.sun)
        loss = F.mse_loss(pred, gt_b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            with torch.no_grad():
                if args.quant != "fp32" and step >= args.qat_start:
                    a_ev, c_ev = ste_quant_vec(a, s_param, args.quant, None)
                else:
                    a_ev, c_ev = a, None
                preds = render_eval(a_ev, sun_w, va_ro, va_rd, args)
                pm, pmin, pmax = psnr_stats(preds, va_gt)
                print(f"  step {step:5d}/{args.steps} | loss {loss.item():.5f} | s {float(s_param.abs()):.3f} | {'tr' if args.use_all else 'va'} {pm:.2f} (min {pmin:.2f}, max {pmax:.2f}) | {time.time()-t0:.1f}s", flush=True)
                if step >= args.qat_start and pm >= best_p:
                    best_p = pm
                    best_pack = (pm, pmin, pmax, c_ev.clone(), float(s_param.abs().item()), sun_w.detach().clone(), a.detach().clone())

    pm, pmin, pmax, codes, s_val, sw_best, a_best = best_pack
    if args.polish > 0:
        codes = polish_discrete(codes, s_val, sw_best, tr_ro, tr_rd, tr_gt, args, E=None, passes=args.polish)
        with torch.no_grad():
            Q = int(args.quant[1:])
            half = (Q - 1) / 2.0
            a_ev = (codes.float() - half) / half * s_val
            preds = render_eval(a_ev, sw_best, va_ro, va_rd, args)
            pm, pmin, pmax = psnr_stats(preds, va_gt)
            print(f"  after polish: {'tr' if args.use_all else 'va'} {pm:.3f} (min {pmin:.2f}, max {pmax:.2f})", flush=True)

    if args.save:
        torch.save({"codes": codes, "s_val": s_val, "sun_w": sw_best, "a": a_best, "args": vars(args), "psnr": pm}, args.save)

    code_str = emit_rec_golf(codes.numpy(), s_val, sw_best.numpy(), args.H, args.L, args.N, args.near, args.far,
                             args.quant, args.wh_mode, args.R, args.sun != "none")
    with open(args.out, "w", encoding="ascii") as f:
        f.write(code_str)
    print(f"EMITTED {args.out}: {len(code_str.encode('ascii'))} B | P={P} | q={args.quant} | s={s_val:.4f} | {'tr' if args.use_all else 'va'}={pm:.3f} dB", flush=True)
    if args.run_eval:
        subprocess.run(["/opt/anaconda3/bin/python", "eval.py", args.out], check=False)


if __name__ == "__main__":
    main()
