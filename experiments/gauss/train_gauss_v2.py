#!/usr/bin/env python3
"""Enhanced 3D Gaussian Splat trainer for smolNeRF with X-mirror symmetry, PCA colors, and falloff options."""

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

# Precomputed PCA basis on train_data.npz foreground RGB (also recomputable inside train)
PCA_MEAN = np.array([0.5372632, 0.4599974, 0.2732910], dtype=np.float32)
PCA_V = np.array(
    [
        [0.70432526, 0.63088375, 0.32544062],
        [-0.37737274, -0.05554469, 0.92439420],
        [0.60126173, -0.77388660, 0.19895680],
    ],
    dtype=np.float32,
)


def load_data(device):
    d = np.load(DATA_PATH)
    imgs = torch.tensor(d["images"], dtype=torch.float32, device=device)
    poses = torch.tensor(d["poses"], dtype=torch.float32, device=device)
    focal = float(d["focal"])
    return imgs, poses, focal


def make_grid(device):
    ys, xs = torch.meshgrid(
        torch.arange(100, dtype=torch.float32, device=device),
        torch.arange(100, dtype=torch.float32, device=device),
        indexing="ij",
    )
    return xs, ys


def compute_visual_hull_points(imgs_np, poses_np, focal, n_grid=41, mirror=False):
    x0 = 0.0 if mirror else -0.7
    xs = np.linspace(x0, 0.7, n_grid // 2 + 1 if mirror else n_grid)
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
    return pts[alive]


def sample_init_gaussians(hull_pts, imgs_np, poses_np, focal, K, seed=42, mirror=False):
    rng = np.random.default_rng(seed)
    # Stratified farthest-point-like init for better coverage!
    pts = hull_pts.astype(np.float32)
    idx0 = rng.integers(len(pts))
    chosen = [idx0]
    dmin = np.sum((pts - pts[idx0]) ** 2, axis=-1)
    for _ in range(1, K):
        # Slightly noisy FPS for diversity across seeds
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        d2 = np.sum((pts - pts[nxt]) ** 2, axis=-1)
        dmin = np.minimum(dmin, d2)
    sel = pts[chosen]
    if mirror:
        sel[:, 0] = np.abs(sel[:, 0])

    # Color init by mean visible projection across views
    cols = np.zeros((K, 3), dtype=np.float32)
    cnts = np.zeros((K, 1), dtype=np.float32)
    for k in range(len(poses_np)):
        p = poses_np[k]
        pc = (sel - p[:3, 3]) @ p[:3, :3]
        dd = -pc[:, 2]
        px = np.clip(np.round(50 + focal * pc[:, 0] / dd).astype(int), 0, 99)
        py = np.clip(np.round(50 - focal * pc[:, 1] / dd).astype(int), 0, 99)
        c = imgs_np[k, py, px]
        m = (c.max(-1) > 0.02)[:, None].astype(np.float32)
        cols += c * m
        cnts += m
    cols = np.where(cnts > 0, cols / np.maximum(cnts, 1), PCA_MEAN[None, :])
    return sel, np.clip(cols, 0.02, 0.98)


def quat_to_mat(q):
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


def decode_colors(raw_c, color_mode, pca_mu, pca_v):
    if color_mode == "rgb":
        return torch.sigmoid(raw_c)
    elif color_mode == "pca2":
        # 2D PCA coefficients mapped smoothly
        c = pca_mu[None, :] + raw_c @ pca_v[:2]
        return c.clamp(0.0, 1.0)
    elif color_mode == "pca1":
        c = pca_mu[None, :] + raw_c[:, :1] * pca_v[0:1]
        return c.clamp(0.0, 1.0)
    else:
        raise ValueError(color_mode)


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
    pca_mu,
    pca_v,
    mode="diag",
    falloff="gauss",
    color_mode="rgb",
    mirror=False,
    fixed_op=None,
    sharpness=1.0,
    eps_cov=0.15,
):
    c_base = decode_colors(raw_c, color_mode, pca_mu, pca_v)
    if fixed_op is not None:
        op_base = torch.full((xyz.shape[0],), fixed_op, dtype=xyz.dtype, device=xyz.device)
    elif falloff == "flattop":
        op_base = torch.exp(raw_op.clamp(-6.0, 4.0))
    else:
        op_base = torch.sigmoid(raw_op)

    s_base = F.softplus(log_s) + 0.005

    if mirror:
        xyz_m = xyz * torch.tensor([-1.0, 1.0, 1.0], device=xyz.device)
        xyz_all = torch.cat([xyz, xyz_m], dim=0)
        s_all = torch.cat([s_base, s_base], dim=0)
        c_all = torch.cat([c_base, c_base], dim=0)
        op_all = torch.cat([op_base, op_base], dim=0)
        if mode == "aniso":
            # Reflect rotation matrix across X=0 plane: R' = S_x R S_x where S_x = diag(-1,1,1)
            # For unit quaternion (w, x, y, z): reflecting across X plane -> (w, x, -y, -z)
            q_m = raw_q * torch.tensor([1.0, 1.0, -1.0, -1.0], device=xyz.device)
            q_all = torch.cat([raw_q, q_m], dim=0)
        else:
            q_all = None
    else:
        xyz_all, s_all, c_all, op_all, q_all = xyz, s_base, c_base, op_base, raw_q

    R = pose[:3, :3]
    t = pose[:3, 3]
    pc = (xyz_all - t) @ R
    d = (-pc[:, 2]).clamp(min=0.1)
    order = torch.argsort(d)

    pc = pc[order]
    d = d[order]
    u = 50.0 + focal * pc[:, 0] / d
    v = 50.0 - focal * pc[:, 1] / d
    c = c_all[order]
    op = op_all[order]
    s = s_all[order]

    dx = xs[None, :, :] - u[:, None, None]
    dy = ys[None, :, :] - v[:, None, None]

    if mode == "iso":
        sig2 = (focal * s.squeeze(-1) / d) ** 2 + eps_cov
        m2 = (dx * dx + dy * dy) / sig2[:, None, None]
    else:
        if mode == "diag":
            M = R.T[None, :, :] * s[:, None, :]
        else:
            Rg = quat_to_mat(q_all[order])
            M = torch.einsum("ij,kjl,kl->kil", R.T, Rg, s)
        fd = focal / d
        rx = pc[:, 0] / d
        ry = pc[:, 1] / d
        JM0 = fd[:, None] * (M[:, 0, :] + rx[:, None] * M[:, 2, :])
        JM1 = fd[:, None] * (-M[:, 1, :] - ry[:, None] * M[:, 2, :])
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
        alpha = op[:, None, None] * torch.exp(-0.5 * (m2.clamp(min=1e-6) ** sharpness))
    elif falloff == "sigmoid":
        alpha = op[:, None, None] * torch.sigmoid(sharpness * (1.0 - m2))
    else:
        raise ValueError(falloff)

    alpha = alpha.clamp(0.0, 0.999)
    cp = torch.cumprod(1.0 - alpha, dim=0)
    ones = torch.ones((1, 100, 100), dtype=alpha.dtype, device=alpha.device)
    T = torch.cat([ones, cp[:-1]], dim=0)
    w = T * alpha
    return torch.einsum("kij,kc->ijc", w, c)


def eval_split(params, imgs, poses, focal, xs, ys, pca_mu, pca_v, indices, **kwargs):
    xyz, log_s, raw_c, raw_op, raw_q = params
    psnrs = []
    with torch.no_grad():
        for idx in indices:
            pred = render_view(xyz, log_s, raw_c, raw_op, raw_q, poses[idx], focal, xs, ys, pca_mu, pca_v, **kwargs)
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
    pca_mu = torch.tensor(PCA_MEAN, device=device)
    pca_v = torch.tensor(PCA_V, device=device)

    train_idx = np.arange(100) if args.use_all_train else np.arange(90)
    val_idx = np.arange(90, 100)

    hull = compute_visual_hull_points(imgs_np[train_idx], poses_np[train_idx], focal, mirror=args.mirror)
    init_pts, init_cols = sample_init_gaussians(hull, imgs_np[train_idx], poses_np[train_idx], focal, args.K, args.seed, mirror=args.mirror)

    xyz = torch.nn.Parameter(torch.tensor(init_pts, device=device))
    isp = math.log(math.exp(args.init_scale) - 1.0)
    if args.mode == "iso":
        log_s = torch.nn.Parameter(torch.full((args.K, 1), isp, dtype=torch.float32, device=device))
    else:
        log_s = torch.nn.Parameter(torch.full((args.K, 3), isp, dtype=torch.float32, device=device))

    if args.color_mode == "rgb":
        raw_c = torch.nn.Parameter(torch.logit(torch.tensor(init_cols, device=device).clamp(0.02, 0.98)))
    elif args.color_mode == "pca2":
        proj = (init_cols - PCA_MEAN[None, :]) @ PCA_V[:2].T
        raw_c = torch.nn.Parameter(torch.tensor(proj, device=device))
    elif args.color_mode == "pca1":
        proj = (init_cols - PCA_MEAN[None, :]) @ PCA_V[:1].T
        raw_c = torch.nn.Parameter(torch.tensor(proj, device=device))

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

    rk = dict(
        mode=args.mode,
        falloff=args.falloff,
        color_mode=args.color_mode,
        mirror=args.mirror,
        fixed_op=args.fixed_op,
        sharpness=args.sharpness,
        eps_cov=args.eps_cov,
    )

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    best_val = -1.0
    best_state = None

    for step in range(1, args.steps + 1):
        batch_idx = rng.choice(train_idx, size=args.batch_views, replace=False)
        opt.zero_grad()
        loss = 0.0
        for vi in batch_idx:
            pred = render_view(xyz, log_s, raw_c, raw_op, raw_q, poses[vi], focal, xs, ys, pca_mu, pca_v, **rk)
            loss = loss + F.mse_loss(pred, imgs[vi])
        loss = loss / args.batch_views
        loss.backward()
        opt.step()
        sched.step()

        with torch.no_grad():
            if args.mirror:
                xyz[:, 0].clamp_(0.0, 0.72)
            else:
                xyz[:, 0].clamp_(-0.72, 0.72)
            xyz[:, 1].clamp_(-1.22, 1.22)
            xyz[:, 2].clamp_(-0.62, 1.12)
            log_s.clamp_(-4.8, -0.4)
            if args.mode == "aniso":
                raw_q.data = F.normalize(raw_q.data, dim=-1)

        if step % args.log_every == 0 or step == args.steps:
            val_mean, val_min, val_max = eval_split((xyz, log_s, raw_c, raw_op, raw_q), imgs, poses, focal, xs, ys, pca_mu, pca_v, val_idx, **rk)
            tr_psnr = -10.0 * math.log10(max(float(loss.item()), 1e-10))
            print(
                f"[{args.name}] step {step:4d}/{args.steps} | tr {tr_psnr:5.2f} dB | "
                f"val {val_mean:5.2f} dB (min {val_min:5.2f}, max {val_max:5.2f}) | {time.time()-t0:.1f}s",
                flush=True,
            )
            if val_mean > best_val:
                best_val = val_mean
                best_state = {
                    "xyz": xyz.detach().cpu().numpy().copy(),
                    "s": (F.softplus(log_s) + 0.005).detach().cpu().numpy().copy(),
                    "c_raw": raw_c.detach().cpu().numpy().copy(),
                    "c": decode_colors(raw_c, args.color_mode, pca_mu, pca_v).detach().cpu().numpy().copy(),
                    "op": (
                        np.full((args.K,), args.fixed_op, np.float32)
                        if args.fixed_op is not None
                        else (
                            torch.exp(raw_op.clamp(-6.0, 4.0)).detach().cpu().numpy().copy()
                            if args.falloff == "flattop"
                            else torch.sigmoid(raw_op).detach().cpu().numpy().copy()
                        )
                    ),
                    "q": F.normalize(raw_q, dim=-1).detach().cpu().numpy().copy(),
                }

    save_path = OUT_DIR / f"{args.name}.npz"
    st = best_state if (not args.use_all_train and best_state is not None) else {
        "xyz": xyz.detach().cpu().numpy(),
        "s": (F.softplus(log_s) + 0.005).detach().cpu().numpy(),
        "c_raw": raw_c.detach().cpu().numpy(),
        "c": decode_colors(raw_c, args.color_mode, pca_mu, pca_v).detach().cpu().numpy(),
        "op": (
            np.full((args.K,), args.fixed_op, np.float32)
            if args.fixed_op is not None
            else (
                torch.exp(raw_op.clamp(-6.0, 4.0)).detach().cpu().numpy()
                if args.falloff == "flattop"
                else torch.sigmoid(raw_op).detach().cpu().numpy()
            )
        ),
        "q": F.normalize(raw_q, dim=-1).detach().cpu().numpy(),
    }
    np.savez(
        save_path,
        **st,
        mode=args.mode,
        falloff=args.falloff,
        color_mode=args.color_mode,
        mirror=int(args.mirror),
        sharpness=args.sharpness,
        eps_cov=args.eps_cov,
        fixed_op=-1.0 if args.fixed_op is None else args.fixed_op,
    )
    print(f"Saved {save_path} (best_val={best_val:.3f} dB)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--mode", choices=["iso", "diag", "aniso"], default="diag")
    ap.add_argument("--falloff", choices=["gauss", "flattop", "super", "sigmoid"], default="gauss")
    ap.add_argument("--color_mode", choices=["rgb", "pca2", "pca1"], default="rgb")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--sharpness", type=float, default=1.0)
    ap.add_argument("--fixed_op", type=float, default=None)
    ap.add_argument("--eps_cov", type=float, default=0.15)
    ap.add_argument("--init_scale", type=float, default=0.14)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch_views", type=int, default=8)
    ap.add_argument("--lr_xyz", type=float, default=0.01)
    ap.add_argument("--lr_s", type=float, default=0.05)
    ap.add_argument("--lr_c", type=float, default=0.05)
    ap.add_argument("--lr_op", type=float, default=0.05)
    ap.add_argument("--lr_q", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=300)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--use_all_train", action="store_true")
    train(ap.parse_args())
