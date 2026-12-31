#!/usr/bin/env python3
"""Gentle zero-clip STE QAT + 3-pass discrete polish refiner for saved clamped checkpoints."""
import argparse
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_nerf import load_data, precompute_rays
from train_rec import forward_rec, render_eval, psnr_stats, polish_discrete
from train_qat_golf import ste_quant_vec
from sprint_sub500 import emit_zeroT


def refine(ckpt, out_path, steps=4000, lr=8e-4, polish=3, seed=0, run_eval=True, force_clip=0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a0 = ck["a"].clone()
    sw0 = ck["sun_w"].clone()
    ca = ck["args"]
    class A: pass
    args = A()
    for k, v in ca.items():
        setattr(args, k, v)
    args.quant = "q92"
    args.wh_mode = "full"
    args.R = 4
    args.sym = "abs"
    args.sun = "scalar"

    tr_imgs, tr_poses, _, _, focal = load_data(10, True)
    device = torch.device("cpu")
    tr_ro, tr_rd = precompute_rays(tr_poses, focal, device)
    tr_gt = torch.from_numpy(tr_imgs).to(device)

    # First evaluate fp32 and pure zero-clip q92
    with torch.no_grad():
        fp_pm, fp_min, fp_max = psnr_stats(render_eval(a0, sw0, tr_ro, tr_rd, args), tr_gt)
        s0 = float(a0.abs().max()) if force_clip <= 0 else float(force_clip)
        q0 = torch.clamp(torch.round(a0 / s0 * 45.5 + 45.5), 0, 91).long()
        aq0 = (q0.float() - 45.5) / 45.5 * s0
        q_pm, q_min, q_max = psnr_stats(render_eval(aq0, sw0, tr_ro, tr_rd, args), tr_gt)
        print(f"[{ckpt}] fp32={fp_pm:.3f} | zero-clip q92(s={s0:.3f})={q_pm:.3f}", flush=True)

    # Gentle STE QAT at constant s0 (NO reset spike!)
    a = nn.Parameter(a0.clone())
    sw = nn.Parameter(sw0.clone())
    s_t = torch.tensor(s0, device=device)
    opt = torch.optim.Adam([
        {"params": [a], "lr": lr},
        {"params": [sw], "lr": lr * 0.2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    V = tr_gt.shape[0]
    B = 1024
    ro_flat = tr_ro[:, None, None, :].expand(V, 100, 100, 3).reshape(-1, 3)
    rd_flat = tr_rd.reshape(-1, 3)
    gt_flat = tr_gt.reshape(-1, 3)
    M_rays = ro_flat.shape[0]
    t_lin = torch.linspace(args.near, args.far, args.N, device=device)
    dt = (args.far - args.near) / (args.N - 1)

    best_p, best_c, best_sw = q_pm, q0.clone(), sw0.clone()
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, M_rays, (B,), device=device)
        ro_b = ro_flat[idx]; rd_b = rd_flat[idx]; gt_b = gt_flat[idx]
        t_j = t_lin[None, :] + (torch.rand(B, args.N, device=device) - 0.5) * dt
        pts = ro_b[:, None, :] + t_j[:, :, None] * rd_b[:, None, :]
        aq, _ = ste_quant_vec(a, s_t, "q92", None)
        pred = forward_rec(aq, sw, pts, ro_b, args.H, args.L, "full", 4, "abs", "scalar")
        loss = F.mse_loss(pred, gt_b)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 1000 == 0 or step == steps:
            with torch.no_grad():
                aq_ev, c_ev = ste_quant_vec(a, s_t, "q92", None)
                pm, pmin, pmax = psnr_stats(render_eval(aq_ev, sw, tr_ro, tr_rd, args), tr_gt)
                if pm > best_p:
                    best_p, best_c, best_sw = pm, c_ev.clone(), sw.detach().clone()
                print(f"  step {step:4d}/{steps} | loss {loss.item():.5f} | tr {pm:.3f} (best {best_p:.3f}) | {time.time()-t0:.1f}s", flush=True)

    # Polish on exact discrete codes
    if polish > 0:
        c_pol = polish_discrete(best_c, s0, best_sw, tr_ro, tr_rd, tr_gt, args, E=None, passes=polish)
        with torch.no_grad():
            aq_p = (c_pol.float() - 45.5) / 45.5 * s0
            pm_p, pmin_p, pmax_p = psnr_stats(render_eval(aq_p, best_sw, tr_ro, tr_rd, args), tr_gt)
            if pm_p > best_p:
                best_p, best_c = pm_p, c_pol
            print(f"  after {polish}p polish: tr {pm_p:.3f} (kept best {best_p:.3f})", flush=True)

    code = emit_zeroT(best_c.numpy(), s0, best_sw.numpy(), args.H, args.L, args.N, args.near, args.far, "q92", out_path)
    print(f"EMITTED {out_path}: {len(code)} B (tr={best_p:.3f} dB)", flush=True)
    if run_eval:
        subprocess.run(["/opt/anaconda3/bin/python", "eval.py", out_path], check=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--polish", type=int, default=3)
    p.add_argument("--force_clip", type=float, default=0.0)
    args = p.parse_args()
    refine(args.ckpt, args.out, args.steps, args.lr, args.polish, force_clip=args.force_clip)
