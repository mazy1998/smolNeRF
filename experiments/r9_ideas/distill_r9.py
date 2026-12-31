#!/usr/bin/env python3
"""Round 9 Track 2: 4-Teacher Ensemble Pseudo-View Distillation (`A1`, 0 B decoder cost!).

3-stage pipeline strictly using data/train_data.npz:
  --stage train_teachers : Train 4 unquantized larger FP NeuS-SIREN teachers (H=128, L=4)
  --stage render_pseudo  : Sample random poses from EXACT training spherical cap,
                           render & average 4 teachers, filter AABB hits, cache float16 npz
  --stage train_student  : Train compact quantized untied NeuS student (H=85 L=4 or H=50 L=3)
                           mixing real train rays + ensemble pseudo-view rays!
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
import train_r6 as T6  # noqa: E402


def build_teacher(H: int, L: int, device: torch.device) -> T6.R4NeRF:
    return T6.R4NeRF(
        arch="untied", H=H, L=L, w0=20.0, act="siren",
        render_head="neus", k_hid=0, k_io=0, view_mode="full",
    ).to(device)


@torch.no_grad()
def render_pose_imgs(model, poses: np.ndarray, focal: float, device: torch.device, N: int = 64) -> np.ndarray:
    i0, j0 = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(i0 - T6.CENTER) / focal, -(j0 - T6.CENTER) / focal, -np.ones_like(i0)], -1).astype(np.float32)
    outs = []
    for v in range(len(poses)):
        c2w = poses[v]
        rd = (dc @ c2w[:3, :3].T).reshape(-1, 3)
        ro = np.broadcast_to(c2w[:3, 3], rd.shape).copy()
        inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
        t1 = (T6.BMIN - ro) * inv
        t2 = (T6.BMAX - ro) * inv
        tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
        tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
        idx = np.where(tf > tn)[0]
        pred = np.zeros((10000, 3), dtype=np.float32)
        if len(idx) > 0:
            ro_t = torch.from_numpy(ro[idx]).to(device)
            rd_t = torch.from_numpy(rd[idx]).to(device)
            tn_t = torch.from_numpy(tn[idx]).to(device)
            tf_t = torch.from_numpy(tf[idx]).to(device)
            chunks = [T6.render_rays(model, ro_t[s:s+512], rd_t[s:s+512], tn_t[s:s+512], tf_t[s:s+512], N=N, jitter=False, qmode="fp")[0].cpu().numpy() for s in range(0, len(idx), 512)]
            pred[idx] = np.concatenate(chunks, 0)
        outs.append(np.clip(pred, 0.0, 1.0).reshape(100, 100, 3))
    return np.stack(outs, 0)


def mean_psnr(preds: np.ndarray, gts: np.ndarray) -> float:
    return float(np.mean([-10.0 * math.log10(max(float(np.mean((p - g) ** 2)), 1e-10)) for p, g in zip(preds, gts)]))


def stage_train_teachers(args: argparse.Namespace):
    device = T6.get_device()
    data = T6.load_rays(use_all=args.use_all, val_count=args.val_count)
    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    rgb_all = torch.from_numpy(data["rgb"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    fg_mask = data["fg"][hit_idx]
    fg_idx_t = torch.from_numpy(np.where(fg_mask)[0]).to(device)
    bg_flag = torch.from_numpy((~fg_mask).astype(np.float32)).to(device)
    n_fg_tot, n_hit = len(fg_idx_t), len(hit_idx)

    seeds = [int(x) for x in args.teacher_seeds.split(",")]
    out_dir = Path(args.teacher_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_renders = []

    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = build_teacher(args.t_H, args.t_L, device)
        opt = torch.optim.Adam(model.parameters(), lr=args.t_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.t_steps, eta_min=args.t_lr * 0.01)
        ema_p = None
        ema_start = int(args.t_steps * 0.5)
        for step in range(1, args.t_steps + 1):
            fg_frac = max(0.0, 0.40 * (1.0 - step / (args.t_steps * 0.45)))
            n_fg = int(args.batch * fg_frac)
            if n_fg > 0:
                idx = torch.cat([fg_idx_t[torch.randint(0, n_fg_tot, (n_fg,), device=device)], torch.randint(0, n_hit, (args.batch - n_fg,), device=device)])
            else:
                idx = torch.randint(0, n_hit, (args.batch,), device=device)
            rp, acc = T6.render_rays(model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx], N=64, jitter=True, qmode="fp")
            loss = F.mse_loss(rp, rgb_all[idx]) + 1e-3 * ((acc * bg_flag[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step >= ema_start:
                if ema_p is None:
                    ema_p = {k: v.detach().clone() for k, v in model.named_parameters()}
                else:
                    with torch.no_grad():
                        for k, v in model.named_parameters():
                            ema_p[k].mul_(0.999).add_(v.detach(), alpha=0.001)
            if step in (args.t_steps // 2, args.t_steps):
                pv = T6.eval_val(model, data, device, N=64, qmode="fp", ss2x2=False)
                print(f"  [teacher s={seed}] step {step:5d}/{args.t_steps} loss={loss.item():.5f} val_fp={pv:.3f} ({time.time()-t0:.1f}s)", flush=True)

        assert ema_p is not None
        st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for k, v in ema_p.items():
            st[k] = v.detach().cpu().clone()
        model.load_state_dict(st)
        model.eval()
        if not args.use_all:
            vr = render_pose_imgs(model, data["val_poses"], data["focal"], device, N=64)
            val_renders.append(vr)
            print(f"  [teacher s={seed}] EMA val_12 = {mean_psnr(vr, data['val_imgs']):.3f} dB", flush=True)
        tp = out_dir / f"teacher_s{seed}.pt"
        torch.save({"state": st, "t_H": args.t_H, "t_L": args.t_L, "seed": seed, "use_all": args.use_all}, tp)
        print(f"  SAVED {tp} ({time.time()-t0:.1f}s)", flush=True)

    if val_renders:
        ens = np.mean(val_renders, axis=0)
        singles = [mean_psnr(r, data["val_imgs"]) for r in val_renders]
        p_ens = mean_psnr(ens, data["val_imgs"])
        print(f"\nTEACHER ENSEMBLE (N={len(val_renders)}, H={args.t_H} L={args.t_L}): singles={[round(x,3) for x in singles]} | MEAN={p_ens:.3f} dB (best_single={max(singles):.3f}, +{p_ens-max(singles):.3f} dB)!", flush=True)


def make_lookat_pose(pos: np.ndarray) -> np.ndarray:
    z = pos / np.linalg.norm(pos)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = x
    c2w[:3, 1] = y
    c2w[:3, 2] = z
    c2w[:3, 3] = pos
    return c2w


def stage_render_pseudo(args: argparse.Namespace):
    device = T6.get_device()
    z = np.load(ROOT / "data" / "train_data.npz")
    poses_all = z["poses"].astype(np.float32)
    focal = float(z["focal"])
    tr_poses = poses_all if args.use_all else poses_all[:-args.val_count]

    # Verify look-at convention strictly from training poses!
    pos_tr = tr_poses[:, :3, 3]
    r_tr = np.linalg.norm(pos_tr, axis=-1)
    sin_el = pos_tr[:, 2] / r_tr
    z_dot = np.mean(np.sum(tr_poses[:, :3, 2] * (pos_tr / r_tr[:, None]), axis=-1))
    # Verify reconstructed pose matches train pose rotation
    rot_errs = [float(np.max(np.abs(make_lookat_pose(tr_poses[i, :3, 3])[:3, :3] - tr_poses[i, :3, :3]))) for i in range(len(tr_poses))]
    print(f"Train poses ({len(tr_poses)}): r=[{r_tr.min():.3f}, {r_tr.max():.3f}] sin_el=[{sin_el.min():.3f}, {sin_el.max():.3f}] z_dot={z_dot:.6f} max_rot_err={max(rot_errs):.6f}", flush=True)
    assert z_dot > 0.999 and max(rot_errs) < 1e-3, f"Look-at convention mismatch! z_dot={z_dot}, max_rot_err={max(rot_errs)}"

    rng = np.random.default_rng(2026)
    pseudo_poses = []
    for _ in range(args.n_pseudo):
        r = rng.uniform(float(r_tr.min()), float(r_tr.max()))
        se = rng.uniform(float(sin_el.min()), float(sin_el.max()))
        ce = math.sqrt(max(0.0, 1.0 - se * se))
        az = rng.uniform(0.0, 2.0 * math.pi)
        pos = np.array([r * ce * math.cos(az), r * ce * math.sin(az), r * se], dtype=np.float32)
        pseudo_poses.append(make_lookat_pose(pos))
    pseudo_poses = np.stack(pseudo_poses, 0)

    tdir = Path(args.teacher_dir)
    tpaths = sorted(tdir.glob("teacher_s*.pt"))
    assert len(tpaths) >= 2, f"Need >=2 teachers in {tdir}, found {len(tpaths)}"
    teachers = []
    for tp in tpaths:
        ck = torch.load(tp, map_location="cpu", weights_only=False)
        m = build_teacher(int(ck["t_H"]), int(ck["t_L"]), device)
        m.load_state_dict(ck["state"])
        m.eval()
        teachers.append(m)
    print(f"Loaded {len(teachers)} teachers; rendering {args.n_pseudo} pseudo-views...", flush=True)

    t0 = time.time()
    ens_sum = np.zeros((args.n_pseudo, 100, 100, 3), dtype=np.float32)
    for ti, m in enumerate(teachers):
        pr = render_pose_imgs(m, pseudo_poses, focal, device, N=64)
        ens_sum += pr
        print(f"  rendered teacher {ti+1}/{len(teachers)} ({time.time()-t0:.1f}s)", flush=True)
    ens_imgs = ens_sum / float(len(teachers))

    fg0 = float(np.mean(ens_imgs[0].max(-1) > 0.02))
    fg_mean = float(np.mean(ens_imgs.max(-1) > 0.02))
    print(f"Pseudo-view sanity: finite={bool(np.all(np.isfinite(ens_imgs)))} range=[{ens_imgs.min():.3f}, {ens_imgs.max():.3f}] fg0={fg0*100:.1f}% fg_mean={fg_mean*100:.1f}%", flush=True)
    assert np.all(np.isfinite(ens_imgs)) and fg_mean > 0.08, "Bad pseudo-views!"

    # Extract hit rays only and save compact float16 npz
    i, j = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(i - T6.CENTER) / focal, -(j - T6.CENTER) / focal, -np.ones_like(i)], -1).astype(np.float32)
    all_ro, all_rd, all_tn, all_tf, all_rgb, all_fg = [], [], [], [], [], []
    for v in range(args.n_pseudo):
        c2w = pseudo_poses[v]
        rd = (dc @ c2w[:3, :3].T).reshape(-1, 3)
        ro = np.broadcast_to(c2w[:3, 3], rd.shape).copy()
        rgb = ens_imgs[v].reshape(-1, 3)
        inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
        t1 = (T6.BMIN - ro) * inv
        t2 = (T6.BMAX - ro) * inv
        tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
        tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
        hit = tf > tn
        fg = (rgb.max(-1) > 0.02) & hit
        all_ro.append(ro[hit]); all_rd.append(rd[hit])
        all_tn.append(tn[hit]); all_tf.append(tf[hit])
        all_rgb.append(rgb[hit]); all_fg.append(fg[hit])

    out_p = Path(args.pseudo_cache)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_p,
        ro=np.concatenate(all_ro).astype(np.float16),
        rd=np.concatenate(all_rd).astype(np.float16),
        tn=np.concatenate(all_tn).astype(np.float16),
        tf=np.concatenate(all_tf).astype(np.float16),
        rgb=np.concatenate(all_rgb).astype(np.float16),
        fg=np.concatenate(all_fg).astype(np.bool_),
    )
    print(f"SAVED {out_p}: {sum(len(x) for x in all_ro):,} hit rays ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def stage_train_student(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = T6.get_device()
    data = T6.load_rays(use_all=args.use_all, val_count=args.val_count)
    hit_idx = np.where(data["hit"])[0]
    ro_r = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_r = torch.from_numpy(data["rd"][hit_idx]).to(device)
    rgb_r = torch.from_numpy(data["rgb"][hit_idx]).to(device)
    tn_r = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_r = torch.from_numpy(data["tf"][hit_idx]).to(device)
    fg_r = data["fg"][hit_idx]
    fg_r_idx = torch.from_numpy(np.where(fg_r)[0]).to(device)
    bg_r = torch.from_numpy((~fg_r).astype(np.float32)).to(device)
    n_fg_r, n_r = len(fg_r_idx), len(hit_idx)

    pc = np.load(args.pseudo_cache)
    ro_p = torch.from_numpy(pc["ro"].astype(np.float32)).to(device)
    rd_p = torch.from_numpy(pc["rd"].astype(np.float32)).to(device)
    tn_p = torch.from_numpy(pc["tn"].astype(np.float32)).to(device)
    tf_p = torch.from_numpy(pc["tf"].astype(np.float32)).to(device)
    rgb_p_gt = torch.from_numpy(pc["rgb"].astype(np.float32)).to(device)
    fg_p = pc["fg"]
    fg_p_idx = torch.from_numpy(np.where(fg_p)[0]).to(device)
    bg_p = torch.from_numpy((~fg_p).astype(np.float32)).to(device)
    n_fg_p, n_p = len(fg_p_idx), len(ro_p)

    model = T6.R4NeRF(
        arch="untied", H=args.H, L=args.L, w0=20.0, act="siren",
        render_head="neus", k_hid=args.k_hid, k_io=9025, view_mode="full",
    ).to(device)
    print(f"[{Path(args.save).stem}] DISTILL STUDENT dev={device} H={args.H} L={args.L} steps={args.steps} use_all={args.use_all} real={n_r:,} pseudo={n_p:,}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)
    step_fp = int(args.steps * args.fp_frac)
    step_mid = int(args.steps * min(0.95, args.fp_frac + (1.0 - args.fp_frac) * 0.5))
    ema_start = int(step_fp * 0.5)
    ema_p = None
    synced = False
    best_fp = -1e9
    best_q = -1e9
    best_state = None
    t0 = time.time()

    for step in range(1, args.steps + 1):
        # Anneal pseudo-view share from 0.50 (FP/noise) down to 0.25 (STE)
        p_frac = 0.50 if step <= step_mid else 0.25
        n_ps = int(args.batch * p_frac)
        n_rl = args.batch - n_ps
        fg_frac = max(0.0, 0.40 * (1.0 - step / (args.steps * 0.45)))

        n_fr = int(n_rl * fg_frac)
        ir = torch.cat([fg_r_idx[torch.randint(0, n_fg_r, (n_fr,), device=device)], torch.randint(0, n_r, (n_rl - n_fr,), device=device)]) if n_fr > 0 else torch.randint(0, n_r, (n_rl,), device=device)
        n_fp = int(n_ps * fg_frac)
        ip = torch.cat([fg_p_idx[torch.randint(0, n_fg_p, (n_fp,), device=device)], torch.randint(0, n_p, (n_ps - n_fp,), device=device)]) if n_fp > 0 else torch.randint(0, n_p, (n_ps,), device=device)

        ro_b = torch.cat([ro_r[ir], ro_p[ip]], 0)
        rd_b = torch.cat([rd_r[ir], rd_p[ip]], 0)
        tn_b = torch.cat([tn_r[ir], tn_p[ip]], 0)
        tf_b = torch.cat([tf_r[ir], tf_p[ip]], 0)
        rgb_b = torch.cat([rgb_r[ir], rgb_p_gt[ip]], 0)
        bg_b = torch.cat([bg_r[ir], bg_p[ip]], 0)

        if step <= step_fp:
            qm = "fp"
        else:
            if not synced:
                for wq in model.Ws:
                    wq.set_best_scale_mse()
                synced = True
            qm = "noise" if step <= step_mid else "ste"

        pr, acc = T6.render_rays(model, ro_b, rd_b, tn_b, tf_b, N=64, jitter=True, qmode=qm)
        loss = F.mse_loss(pr, rgb_b) + 1e-3 * ((acc * bg_b) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step >= ema_start:
            if ema_p is None:
                ema_p = {k: v.detach().clone() for k, v in model.named_parameters()}
            else:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        ema_p[k].mul_(0.999).add_(v.detach(), alpha=0.001)

        if step == step_fp or step == step_mid or step % args.eval_every == 0 or step == args.steps:
            pf = T6.eval_val(model, data, device, N=64, qmode="fp", ss2x2=False)
            pq = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
            ema_s = ""
            if ema_p is not None and step > step_fp:
                bak = {k: v.detach().clone() for k, v in model.named_parameters()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(ema_p[k])
                pe = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
                ema_s = f" ema={pe:.3f}"
                if pe > best_q:
                    best_q = pe
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(bak[k])
            if pq > best_q and step >= step_fp:
                best_q = pq
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_fp = max(best_fp, pf)
            bv = math.exp(min(model.log_beta.item(), math.log(90.0)))
            print(f"  step {step:5d}/{args.steps} [{qm:5s}] pf={p_frac:.2f} loss={loss.item():.5f} fp={pf:.3f} q={pq:.3f}{ema_s} beta={bv:.1f} ({time.time()-t0:.1f}s)", flush=True)

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ema_p is not None:
        for k, v in ema_p.items():
            final_ema_state[k] = v.detach().cpu().clone()

    save_args = {
        "arch": "untied", "H": args.H, "L": args.L, "w0": 20.0,
        "act": "siren", "render_head": "neus", "k_hid": args.k_hid,
        "k_io": 9025, "view_mode": "full", "cam_gain": False,
        "steps": args.steps, "fp_frac": args.fp_frac, "use_all": args.use_all,
        "val_count": args.val_count, "seed": args.seed, "distilled": True,
    }
    sp = Path(args.save)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": best_state if best_state is not None else final_state,
        "final_state": final_state,
        "final_ema_state": final_ema_state,
        "args": save_args,
        "best_q": best_q,
        "best_fp": best_fp,
    }, sp)
    print(f"SAVED {sp}: best_fp={best_fp:.3f} | best_q={best_q:.3f} dB | {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train_teachers", "render_pseudo", "train_student"], required=True)
    ap.add_argument("--teacher_dir", required=True)
    ap.add_argument("--pseudo_cache", default="")
    ap.add_argument("--t_H", type=int, default=128)
    ap.add_argument("--t_L", type=int, default=4)
    ap.add_argument("--t_steps", type=int, default=25000)
    ap.add_argument("--t_lr", type=float, default=3e-3)
    ap.add_argument("--teacher_seeds", default="101,102,103,104")
    ap.add_argument("--n_pseudo", type=int, default=200)
    ap.add_argument("--H", type=int, default=85)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--k_hid", type=int, default=49)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--fp_frac", type=float, default=0.72)
    ap.add_argument("--val_count", type=int, default=12)
    ap.add_argument("--use_all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    if args.stage == "train_teachers":
        stage_train_teachers(args)
    elif args.stage == "render_pseudo":
        stage_render_pseudo(args)
    else:
        stage_train_student(args)


if __name__ == "__main__":
    main()
