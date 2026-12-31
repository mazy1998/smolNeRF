#!/usr/bin/env python3
"""Fast PyTorch trainer & evaluator for ultra-compact 3D Gaussian splats (smolNeRF)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "train_data.npz"
OUT_DIR = Path(__file__).resolve().parent / "runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data(device):
    d = np.load(DATA_PATH)
    imgs = torch.tensor(d["images"], dtype=torch.float32, device=device)  # (100,100,100,3)
    poses = torch.tensor(d["poses"], dtype=torch.float32, device=device)  # (100,4,4)
    focal = float(d["focal"])
    return imgs, poses, focal


def make_grid(device):
    ys, xs = torch.meshgrid(
        torch.arange(100, dtype=torch.float32, device=device),
        torch.arange(100, dtype=torch.float32, device=device),
        indexing="ij",
    )
    return xs, ys  # (100,100) each; pixel col=x, row=y


def compute_visual_hull_points(imgs_np, poses_np, focal, n_grid=41, rng=None):
    xs = np.linspace(-0.7, 0.7, n_grid)
    ys = np.linspace(-1.2, 1.2, n_grid)
    zs = np.linspace(-0.6, 1.05, n_grid)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx, gy, gz], -1).reshape(-1, 3)
    fg = imgs_np.max(-1) > 0.02
    alive = np.ones(len(pts), dtype=bool)
    for k in range(len(poses_np)):
        p = poses_np[k]
        pc = (pts[alive] - p[:3, 3]) @ p[:3, :3]
        dd = -pc[:, 2]
        px = np.round(50 + focal * pc[:, 0] / dd).astype(int)
        py = np.round(50 - focal * pc[:, 1] / dd).astype(int)
        inb = (px >= 0) & (px < 100) & (py >= 0) & (py < 100)
        ok = np.zeros(alive.sum(), dtype=bool)
        ok[inb] = fg[k, py[inb], px[inb]]
        alive[alive] = ok
    hull = pts[alive]
    # Also compute mean visible RGB for each hull point
    return hull


def sample_init_gaussians(hull_pts, imgs_np, poses_np, focal, K, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(hull_pts), size=K, replace=(K > len(hull_pts)))
    pts = hull_pts[idx].astype(np.float32)
    if K > len(hull_pts):
        pts += rng.normal(0, 0.03, pts.shape).astype(np.float32)
    # Initialize colors as median/mean projection across views
    cols = np.zeros((K, 3), dtype=np.float32)
    cnts = np.zeros((K, 1), dtype=np.float32)
    for k in range(len(poses_np)):
        p = poses_np[k]
        pc = (pts - p[:3, 3]) @ p[:3, :3]
        dd = -pc[:, 2]
        px = np.clip(np.round(50 + focal * pc[:, 0] / dd).astype(int), 0, 99)
        py = np.clip(np.round(50 - focal * pc[:, 1] / dd).astype(int), 0, 99)
        c = imgs_np[k, py, px]
        m = (c.max(-1) > 0.02)[:, None].astype(np.float32)
        cols += c * m
        cnts += m
    cols = np.where(cnts > 0, cols / np.maximum(cnts, 1), np.array([[0.53, 0.45, 0.27]], np.float32))
    return pts, np.clip(cols, 0.02, 0.98)


def quat_to_mat(q):
    # q: (K, 4) -> (K, 3, 3)
    q = F.normalize(q, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], -1),
            torch.stack([r10, r11, r12], -1),
            torch.stack([r20, r21, r22], -1),
        ],
        -2,
    )


def render_view(
    xyz,
    log_s,
    raw_c,
    raw_op,
    raw_q,
    pose,
    focal,
    xs,
    ys,
    mode="iso",
    falloff="gauss",
    fixed_op=None,
    sharpness=1.0,
    eps_cov=0.15,
):
    """Differentiable 2D EWA Gaussian splatting with exact black background."""
    R = pose[:3, :3]  # (3, 3) c2w
    t = pose[:3, 3]   # (3,)
    pc = (xyz - t) @ R  # (K, 3) in OpenGL camera frame
    d = (-pc[:, 2]).clamp(min=0.1)  # (K,)
    order = torch.argsort(d)  # front-to-back

    pc = pc[order]
    d = d[order]
    u = 50.0 + focal * pc[:, 0] / d  # (K,)
    v = 50.0 - focal * pc[:, 1] / d  # (K,)

    c = torch.sigmoid(raw_c[order])  # (K, 3)
    if fixed_op is not None:
        op = torch.full_like(d, fixed_op)
    else:
        op = raw_op[order]
        if falloff == "flattop":
            op = torch.exp(op.clamp(-6.0, 4.0))
        else:
            op = torch.sigmoid(op)

    dx = xs[None, :, :] - u[:, None, None]  # (K,100,100)
    dy = ys[None, :, :] - v[:, None, None]

    if mode == "iso":
        s = F.softplus(log_s[order].squeeze(-1)) + 0.005  # (K,)
        sig2 = (focal * s / d) ** 2 + eps_cov  # (K,)
        m2 = (dx * dx + dy * dy) / sig2[:, None, None]
    else:
        s = F.softplus(log_s[order]) + 0.005  # (K, 3)
        if mode == "diag":
            # Sigma_world = diag(s^2)
            # Sigma_cam = R.T @ diag(s^2) @ R
            Rs = R.T[:, None, :] * s[None, :, :]  # wait: clearer below
            # For each k: Sigma_cam[k] = R.T @ diag(s[k]^2) @ R
            # (3, 3) @ diag -> Rt_s[i, j] = R[j, i] * s[k, j]
            M = R.T[None, :, :] * s[:, None, :]  # (K, 3, 3)
        else:  # full aniso
            q = raw_q[order]
            Rg = quat_to_mat(q)  # (K, 3, 3)
            # Sigma_cam = R.T @ Rg @ diag(s^2) @ Rg.T @ R
            M = torch.einsum("ij,kjl,kl->kil", R.T, Rg, s)  # (K, 3, 3)

        # Jacobian J = (f/d) * [[1, 0, pc0/d], [0, -1, -pc1/d]]
        fd = focal / d
        rx = pc[:, 0] / d
        ry = pc[:, 1] / d
        # Row 0 of J @ M: fd * (M[:,0,:] + rx * M[:,2,:])
        # Row 1 of J @ M: fd * (-M[:,1,:] - ry * M[:,2,:])
        JM0 = fd[:, None] * (M[:, 0, :] + rx[:, None] * M[:, 2, :])  # (K, 3)
        JM1 = fd[:, None] * (-M[:, 1, :] - ry[:, None] * M[:, 2, :])  # (K, 3)
        a00 = (JM0 * JM0).sum(-1) + eps_cov
        a11 = (JM1 * JM1).sum(-1) + eps_cov
        a01 = (JM0 * JM1).sum(-1)
        det = (a00 * a11 - a01 * a01).clamp(min=1e-4)
        inv00 = a11 / det
        inv11 = a00 / det
        inv01 = -a01 / det
        m2 = (
            inv00[:, None, None] * dx * dx
            + 2.0 * inv01[:, None, None] * dx * dy
            + inv11[:, None, None] * dy * dy
        )

    m2 = m2.clamp(max=40.0)
    if falloff == "gauss":
        alpha = op[:, None, None] * torch.exp(-0.5 * m2)
    elif falloff == "flattop":
        alpha = (op[:, None, None] * torch.exp(-0.5 * m2)).clamp(max=0.999)
    elif falloff == "super":
        # Smooth ellipsoid / super-Gaussian: sharp edge!
        alpha = op[:, None, None] * torch.exp(-0.5 * (m2 ** sharpness))
    elif falloff == "sigmoid":
        alpha = op[:, None, None] * torch.sigmoid(sharpness * (1.0 - m2))
    else:
        raise ValueError(falloff)

    alpha = alpha.clamp(0.0, 0.999)
    # Exact transmittance T_k = prod_{j<k} (1 - alpha_j)
    one_minus_a = 1.0 - alpha
    cp = torch.cumprod(one_minus_a, dim=0)
    ones = torch.ones((1, 100, 100), dtype=alpha.dtype, device=alpha.device)
    T = torch.cat([ones, cp[:-1]], dim=0)
    w = T * alpha  # (K, 100, 100)
    # rgb = sum_k w_k * c_k
    rgb = torch.einsum("kij,kc->ijc", w, c)
    return rgb


def eval_split(params, imgs, poses, focal, xs, ys, indices, **kwargs):
    xyz, log_s, raw_c, raw_op, raw_q = params
    psnrs = []
    with torch.no_grad():
        for idx in indices:
            pred = render_view(xyz, log_s, raw_c, raw_op, raw_q, poses[idx], focal, xs, ys, **kwargs)
            mse = float(F.mse_loss(pred.clamp(0, 1), imgs[idx]).item())
            psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    imgs, poses, focal = load_data(device)
    imgs_np = imgs.cpu().numpy()
    poses_np = poses.cpu().numpy()
    xs, ys = make_grid(device)

    if args.use_all_train:
        train_idx = np.arange(100)
        val_idx = np.arange(90, 100)
    else:
        train_idx = np.arange(90)
        val_idx = np.arange(90, 100)

    hull = compute_visual_hull_points(imgs_np[train_idx], poses_np[train_idx], focal)
    init_pts, init_cols = sample_init_gaussians(hull, imgs_np[train_idx], poses_np[train_idx], focal, args.K, args.seed)

    xyz = torch.nn.Parameter(torch.tensor(init_pts, device=device))
    init_s = args.init_scale
    # inverse softplus
    isp = math.log(math.exp(init_s) - 1.0)
    if args.mode == "iso":
        log_s = torch.nn.Parameter(torch.full((args.K, 1), isp, dtype=torch.float32, device=device))
    else:
        log_s = torch.nn.Parameter(torch.full((args.K, 3), isp, dtype=torch.float32, device=device))
    raw_c = torch.nn.Parameter(torch.logit(torch.tensor(init_cols, device=device).clamp(0.02, 0.98)))
    if args.falloff == "flattop":
        raw_op = torch.nn.Parameter(torch.full((args.K,), 1.0, dtype=torch.float32, device=device))
    else:
        raw_op = torch.nn.Parameter(torch.full((args.K,), 1.5, dtype=torch.float32, device=device))
    q0 = torch.zeros((args.K, 4), dtype=torch.float32, device=device)
    q0[:, 0] = 1.0
    raw_q = torch.nn.Parameter(q0)

    opt_params = [
        {"params": [xyz], "lr": args.lr_xyz},
        {"params": [log_s], "lr": args.lr_s},
        {"params": [raw_c], "lr": args.lr_c},
    ]
    if args.fixed_op is None:
        opt_params.append({"params": [raw_op], "lr": args.lr_op})
    if args.mode == "aniso":
        opt_params.append({"params": [raw_q], "lr": args.lr_q})

    opt = torch.optim.Adam(opt_params)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=0.05)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    rk = dict(
        mode=args.mode,
        falloff=args.falloff,
        fixed_op=args.fixed_op,
        sharpness=args.sharpness,
        eps_cov=args.eps_cov,
    )

    for step in range(1, args.steps + 1):
        batch_idx = rng.choice(train_idx, size=args.batch_views, replace=False)
        opt.zero_grad()
        loss = 0.0
        for vi in batch_idx:
            pred = render_view(xyz, log_s, raw_c, raw_op, raw_q, poses[vi], focal, xs, ys, **rk)
            gt = imgs[vi]
            loss = loss + F.mse_loss(pred, gt)
        loss = loss / args.batch_views
        loss.backward()
        opt.step()
        sched.step()

        # Clamp xyz softly to bbox to prevent escaping gaussians
        with torch.no_grad():
            xyz[:, 0].clamp_(-0.75, 0.75)
            xyz[:, 1].clamp_(-1.25, 1.25)
            xyz[:, 2].clamp_(-0.65, 1.15)
            # Clamp log_s so scale stays reasonable
            log_s.clamp_(-4.5, -0.5)

        if step % args.log_every == 0 or step == args.steps:
            val_mean, val_min, val_max = eval_split((xyz, log_s, raw_c, raw_op, raw_q), imgs, poses, focal, xs, ys, val_idx, **rk)
            tr_psnr = -10.0 * math.log10(max(float(loss.item()), 1e-10))
            print(
                f"[{args.name}] step {step:4d}/{args.steps} | tr {tr_psnr:5.2f} dB | "
                f"val {val_mean:5.2f} dB (min {val_min:5.2f}, max {val_max:5.2f}) | {time.time()-t0:.1f}s",
                flush=True,
            )

    save_path = OUT_DIR / f"{args.name}.npz"
    np.savez(
        save_path,
        xyz=xyz.detach().cpu().numpy(),
        s=(F.softplus(log_s) + 0.005).detach().cpu().numpy(),
        c=torch.sigmoid(raw_c).detach().cpu().numpy(),
        op=(
            np.full((args.K,), args.fixed_op, np.float32)
            if args.fixed_op is not None
            else (
                torch.exp(raw_op.clamp(-6.0, 4.0)).detach().cpu().numpy()
                if args.falloff == "flattop"
                else torch.sigmoid(raw_op).detach().cpu().numpy()
            )
        ),
        q=F.normalize(raw_q, dim=-1).detach().cpu().numpy(),
        mode=args.mode,
        falloff=args.falloff,
        sharpness=args.sharpness,
        eps_cov=args.eps_cov,
        fixed_op=-1.0 if args.fixed_op is None else args.fixed_op,
    )
    print(f"Saved {save_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--mode", choices=["iso", "diag", "aniso"], default="iso")
    ap.add_argument("--falloff", choices=["gauss", "flattop", "super", "sigmoid"], default="gauss")
    ap.add_argument("--sharpness", type=float, default=1.0)
    ap.add_argument("--fixed_op", type=float, default=None)
    ap.add_argument("--eps_cov", type=float, default=0.15)
    ap.add_argument("--init_scale", type=float, default=0.12)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch_views", type=int, default=4)
    ap.add_argument("--lr_xyz", type=float, default=0.02)
    ap.add_argument("--lr_s", type=float, default=0.06)
    ap.add_argument("--lr_c", type=float, default=0.08)
    ap.add_argument("--lr_op", type=float, default=0.08)
    ap.add_argument("--lr_q", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--use_all_train", action="store_true")
    train(ap.parse_args())
