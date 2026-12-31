#!/usr/bin/env python3
"""Ultra-smol sub-520B / sub-500B zero-T Weight-Tied Recurrent SIREN sprint!
Fixes QAT spike by training smooth fp32 -> optimal clip-scale grid search -> exact 2-pass discrete polish.
"""
import argparse
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_nerf import load_data, precompute_rays, CAM_R
from train_rec import init_rec, forward_rec, render_eval, psnr_stats, polish_discrete
from emit_rec_best import best_rational_sun
from pack_utils import encode_rb92, fmt_float


def emit_zeroT(codes_np, s_val, sun_w, H, L, N, near, far, quant="q92", out_path=""):
    P = len(codes_np)
    codes_np = np.asarray(codes_np, dtype=np.int64).copy()
    Q = int(quant[1:])
    half = (Q - 1) / 2.0

    # Flip ALL 4 output channels so z=1/(1+exp(h@w+b)) gives standard (alpha, r, g, b)
    # enabling exact zero-T update: o += (z[:,1:] - o) * z[:,:1]
    i_wo = 3 * H + H + H * H + H
    codes_np[i_wo:] = (Q - 1) - codes_np[i_wo:]

    sun_expr = best_rational_sun(sun_w)
    step = s_val / half
    step_s = fmt_float(step, 4)
    # Use short integer divisor /D when exact (within 0.2%)
    scale_expr = f'*{step_s}'
    if quant == "q92":
        d_round = round(1.0 / step)
        if d_round > 0 and abs(1.0 / d_round - step) / step < 0.005:
            cand = f'/{d_round}'
            if len(cand) < len(scale_expr):
                scale_expr = cand

    if quant == "q92":
        if codes_np[-1] + 35 == 92:
            codes_np[-1] = 56
        pay = encode_rb92(codes_np)
        unpack = f'a=(frombuffer(rb"{pay}","B")-80.5){scale_expr}'
        sep = ";"
    elif quant == "q32":
        n = 0
        for v in reversed(codes_np.tolist()):
            n = n * 32 + int(v)
        while True:
            digits = []
            tmp = n
            while tmp > 0:
                tmp, r = divmod(tmp, 92)
                digits.append(r)
            digits.reverse()
            if digits and digits[-1] + 35 == 92:
                codes_np[-1] = 1 if codes_np[-1] == 0 else codes_np[-1] - 1
                n = 0
                for v in reversed(codes_np.tolist()):
                    n = n * 32 + int(v)
            else:
                break
        pay = "".join(chr(d + 35) for d in digits)
        unpack = f'n=0\nfor c in rb"{pay}":n=n*92+c-35\na=(array([n>>i*5&31 for i in range({P})])-15.5)*{step_s}'
        sep = "\n"
    elif quant == "q16":
        n = 0
        for v in reversed(codes_np.tolist()):
            n = n * 16 + int(v)
        while True:
            digits = []
            tmp = n
            while tmp > 0:
                tmp, r = divmod(tmp, 92)
                digits.append(r)
            digits.reverse()
            if digits and digits[-1] + 35 == 92:
                codes_np[-1] = 1 if codes_np[-1] == 0 else codes_np[-1] - 1
                n = 0
                for v in reversed(codes_np.tolist()):
                    n = n * 16 + int(v)
            else:
                break
        pay = "".join(chr(d + 35) for d in digits)
        unpack = f'n=0\nfor c in rb"{pay}":n=n*92+c-35\na=(array([n>>i*4&15 for i in range({P})])-7.5)*{step_s}'
        sep = "\n"
    else:
        raise ValueError(quant)

    code = (
        f'from numpy import *{sep}{unpack};w=a[:-4].reshape(-1,{H})\n'
        f'def r(p,f):\n'
        f' m=100;k=arange(m*m);t=p[:3,3];d=c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f;o=0\n'
        f' for s in r_[{fmt_float(far,2)}:{fmt_float(near,2)}:{N}j]:\n'
        f'  x=t+d*s;x.T[0]=abs(x.T[0]);h=sin(x@w[:3]+w[3])\n'
        f'  for _ in[0]*{L-1}:h=sin(h@w[4:{4+H}]+w[{4+H}])\n'
        f'  z=1/(1+exp(h@w[{5+H}:].T+a[-4:]));o+=(z[:,1:]-o)*z[:,:1]\n'
        f' return o.reshape(m,m,3){sun_expr}'
    )
    if out_path:
        with open(out_path, "w", encoding="ascii") as f:
            f.write(code)
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=int, default=8)
    p.add_argument("--L", type=int, default=8)
    p.add_argument("--N", type=int, default=28)
    p.add_argument("--near", type=float, default=2.8)
    p.add_argument("--far", type=float, default=5.4)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--batch_rays", type=int, default=1024)
    p.add_argument("--polish", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--quant", default="q92")
    p.add_argument("--clamp", type=float, default=2.2)
    p.add_argument("--use_all", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--save", default="")
    p.add_argument("--wh_mode", default="full")
    p.add_argument("--R", type=int, default=4)
    p.add_argument("--sym", default="abs")
    p.add_argument("--sun", default="scalar")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    tr_imgs, tr_poses, va_imgs, va_poses, focal = load_data(10, args.use_all)
    tr_ro, tr_rd = precompute_rays(tr_poses, focal, device)
    va_ro, va_rd = precompute_rays(va_poses, focal, device)
    tr_gt = torch.from_numpy(tr_imgs).to(device)
    va_gt = torch.from_numpy(va_imgs).to(device)

    a = nn.Parameter(init_rec(args.H, args.L, 3.0, "full", 4, "abs", device))
    sun_w = nn.Parameter(torch.tensor([0.21, -0.16, 0.30], device=device))
    opt = torch.optim.Adam([
        {"params": [a], "lr": args.lr},
        {"params": [sun_w], "lr": args.lr * 0.3},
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

    best_fp = (-1.0, None, None)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, M_rays, (B,), device=device)
        ro_b = ro_flat[idx]; rd_b = rd_flat[idx]; gt_b = gt_flat[idx]
        t_j = t_lin[None, :] + (torch.rand(B, args.N, device=device) - 0.5) * dt
        pts = ro_b[:, None, :] + t_j[:, :, None] * rd_b[:, None, :]
        pred = forward_rec(a, sun_w, pts, ro_b, args.H, args.L, "full", 4, "abs", "scalar")
        loss = F.mse_loss(pred, gt_b)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if args.clamp > 0:
            with torch.no_grad():
                a.clamp_(-args.clamp, args.clamp)
        if step % 3000 == 0 or step == args.steps:
            with torch.no_grad():
                pm, pmin, pmax = psnr_stats(render_eval(a, sun_w, va_ro, va_rd, args), va_gt)
                if pm > best_fp[0]:
                    best_fp = (pm, a.detach().clone(), sun_w.detach().clone())
                print(f"  [H{args.H}L{args.L} {args.quant}] step {step:5d}/{args.steps} | loss {loss.item():.5f} | fp32 {pm:.2f} (min {pmin:.2f}, max {pmax:.2f}) | {time.time()-t0:.1f}s", flush=True)

    fp_pm, a_b, sw_b = best_fp
    Q = int(args.quant[1:])
    half = (Q - 1) / 2.0

    # Grid search exact best clip scale s (using exact rounded 4-digit step!)
    best_q = (-1.0, None, None)
    with torch.no_grad():
        mx = float(a_b.abs().max())
        for cs in np.linspace(0.60, 1.0, 17):
            s = mx * cs
            step_r = float(fmt_float(s / half, 4))
            codes = torch.clamp(torch.round(a_b / step_r + half), 0, Q - 1).long()
            aq = (codes.float() - half) * step_r
            pm, pmin, pmax = psnr_stats(render_eval(aq, sw_b, va_ro, va_rd, args), va_gt)
            if pm > best_q[0]:
                best_q = (pm, codes, step_r * half, step_r, cs)
    q_pm, codes, s_val, step_r, cs = best_q
    print(f"  best {args.quant} before polish: {q_pm:.3f} dB (fp32 {fp_pm:.3f}, clip={cs:.2f}, step={step_r})", flush=True)

    if args.polish > 0:
        codes = polish_discrete(codes, s_val, sw_b, tr_ro, tr_rd, tr_gt, args, E=None, passes=args.polish)
        with torch.no_grad():
            aq = (codes.float() - half) * step_r
            q_pm, pmin, pmax = psnr_stats(render_eval(aq, sw_b, va_ro, va_rd, args), va_gt)
            print(f"  after {args.polish}-pass polish: {q_pm:.3f} dB (min {pmin:.2f}, max {pmax:.2f})", flush=True)

    if args.save:
        torch.save({"codes": codes, "s_val": s_val, "sun_w": sw_b, "a": a_b, "args": vars(args), "psnr": q_pm}, args.save)

    code = emit_zeroT(codes.numpy(), s_val, sw_b.numpy(), args.H, args.L, args.N, args.near, args.far, args.quant, args.out)
    print(f"EMITTED {args.out}: {len(code.encode('ascii'))} B", flush=True)
    if args.run_eval:
        subprocess.run(["/opt/anaconda3/bin/python", "eval.py", args.out], check=False)


if __name__ == "__main__":
    main()
