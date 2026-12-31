#!/usr/bin/env python3
"""Fast pure coordinate-MLP NeRF trainer for sub-30KB studio submissions.

Trains strictly on data/train_data.npz (views 0..99). NEVER touches tiny_nerf_data.npz.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/Users/mazeyarmoeini/Desktop/dev/smolNeRF")
TRAIN_DATA = ROOT / "data" / "train_data.npz"

# Tight visual-hull AABB verified on train_data.npz (0/330,975 missed fg pixels)
BMIN = np.array([-0.71, -1.20, -0.62], dtype=np.float32)
BMAX = np.array([0.71, 1.20, 1.11], dtype=np.float32)


def get_device(pref="mps"):
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_train_npz():
    d = np.load(TRAIN_DATA)
    images = d["images"].astype(np.float32)  # (100, 100, 100, 3)
    poses = d["poses"].astype(np.float32)    # (100, 4, 4)
    focal = float(d["focal"])
    return images, poses, focal


def make_base_dirs(focal, H=100, W=100):
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    dirs = np.stack([(i - W / 2) / focal, -(j - H / 2) / focal, -np.ones_like(i)], -1)
    return dirs.astype(np.float32)


def ray_aabb_intersect(ro, rd, bmin=BMIN, bmax=BMAX):
    """Vectorized ray-AABB slab intersection. ro: (..., 3), rd: (..., 3)."""
    invd = 1.0 / np.where(np.abs(rd) < 1e-8, 1e-8, rd)
    ta = (bmin - ro) * invd
    tb = (bmax - ro) * invd
    tn = np.maximum.reduce(np.minimum(ta, tb), axis=-1)
    tf = np.minimum.reduce(np.maximum(ta, tb), axis=-1)
    tn = np.maximum(tn, 0.0)
    hit = tf > tn
    return tn, tf, hit


def pos_enc_torch(x, L, scale=1.0):
    """x: (..., D) -> (..., D * (1 + 2L)). Uses 2^k * scale frequencies."""
    out = [x]
    for k in range(L):
        f = (2.0 ** k) * scale
        out.append(torch.sin(x * f))
        out.append(torch.cos(x * f))
    return torch.cat(out, dim=-1)


def sh_basis_torch(d, deg=2):
    """d: (..., 3) unit ray direction."""
    x, y, z = d[..., 0:1], d[..., 1:2], d[..., 2:3]
    b = [torch.ones_like(x)]
    if deg >= 1:
        b += [x, y, z]
    if deg >= 2:
        b += [x * y, y * z, z * x, x * x - y * y, 3.0 * z * z - 1.0]
    if deg >= 3:
        b += [
            y * (3 * x * x - y * y),
            x * y * z,
            y * (4 * z * z - x * x - y * y),
            z * (2 * z * z - 3 * x * x - 3 * y * y),
            x * (4 * z * z - x * x - y * y),
            z * (x * x - y * y),
            x * (x * x - 3 * y * y),
        ]
    return torch.cat(b, dim=-1)


class StudioMLP(nn.Module):
    def __init__(
        self,
        H=96,
        n_layers=4,
        L_pe=6,
        pe_scale=math.pi,
        act="silu",
        skip_mode="res",
        view_mode="none",
        L_dir=2,
        dir_H=32,
        sh_deg=2,
        sigma_act="softplus",
        siren_w0=12.0,
        use_iso_scale=True,
        tied_layers=False,
    ):
        super().__init__()
        self.H = H
        self.n_layers = n_layers
        self.L_pe = L_pe
        self.pe_scale = pe_scale
        self.act_name = act
        self.skip_mode = skip_mode  # 'none', 'res', 'concat'
        self.view_mode = view_mode  # 'none', 'mlp', 'sh'
        self.L_dir = L_dir
        self.dir_H = dir_H
        self.sh_deg = sh_deg
        self.sigma_act = sigma_act
        self.siren_w0 = siren_w0
        self.use_iso_scale = use_iso_scale
        self.tied_layers = tied_layers

        in_dim = 3 * (1 + 2 * L_pe) if L_pe > 0 else 3
        self.in_dim = in_dim

        # Trunk
        self.fc_in = nn.Linear(in_dim, H)
        self.concat_idx = n_layers // 2 if skip_mode == "concat" else -1
        if tied_layers:
            self.fc_shared = nn.Linear(H, H)
            self.fcs = nn.ModuleList([])
        else:
            fcs = []
            for i in range(n_layers - 1):
                d_in = H + in_dim if i == self.concat_idx - 1 else H
                fcs.append(nn.Linear(d_in, H))
            self.fcs = nn.ModuleList(fcs)

        # Output head
        if view_mode == "none":
            self.fc_out = nn.Linear(H, 4)
        elif view_mode == "sh":
            n_sh = (sh_deg + 1) ** 2
            self.n_sh = n_sh
            self.fc_out = nn.Linear(H, 1 + 3 * n_sh)
        elif view_mode == "mlp":
            dir_dim = 3 * (1 + 2 * L_dir)
            self.fc_sigma = nn.Linear(H, 1)
            self.fc_feat = nn.Linear(H, dir_H)
            self.fc_dir1 = nn.Linear(dir_H + dir_dim, dir_H)
            self.fc_rgb = nn.Linear(dir_H, 3)
        else:
            raise ValueError(view_mode)

        self._init_weights()

    def _init_weights(self):
        if self.act_name == "sin" and self.L_pe == 0:
            nn.init.uniform_(self.fc_in.weight, -1 / self.in_dim, 1 / self.in_dim)
            for fc in self.fcs:
                b = math.sqrt(6 / fc.in_features) / self.siren_w0
                nn.init.uniform_(fc.weight, -b, b)
            if self.tied_layers:
                b = math.sqrt(6 / self.H) / self.siren_w0
                nn.init.uniform_(self.fc_shared.weight, -b, b)
        elif self.act_name == "sin":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
        else:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_uniform_(m.weight, a=0.0, nonlinearity="relu")
                    nn.init.zeros_(m.bias)
        # Mild negative sigma bias so initial scene is semi-transparent
        if self.view_mode in ("none", "sh"):
            with torch.no_grad():
                self.fc_out.bias[0] = -1.0 if self.sigma_act == "softplus" else 0.0
        else:
            with torch.no_grad():
                self.fc_sigma.bias[0] = -1.0 if self.sigma_act == "softplus" else 0.0

    def _act(self, x):
        if self.act_name == "relu":
            return F.relu(x)
        elif self.act_name == "silu":
            return F.silu(x)
        elif self.act_name == "gelu":
            return F.gelu(x)
        elif self.act_name == "sin":
            return torch.sin(x)
        elif self.act_name == "siren":
            return torch.sin(self.siren_w0 * x)
        else:
            raise ValueError(self.act_name)

    def _encode_x(self, x):
        if self.use_iso_scale:
            # Map visual hull [-0.71,0.71]x[-1.2,1.2]x[-0.62,1.11] to ~[-1,1]
            c = torch.tensor([0.0, 0.0, 0.245], device=x.device, dtype=x.dtype)
            s = torch.tensor([1.0 / 0.71, 1.0 / 1.20, 1.0 / 0.865], device=x.device, dtype=x.dtype)
            xn = (x - c) * s
        else:
            xn = x
        if self.L_pe > 0:
            return pos_enc_torch(xn, self.L_pe, scale=self.pe_scale)
        return xn

    def forward(self, x, d=None):
        """x: (M, 3), d: (M, 3) unit dirs or None. Returns sigma_raw (M,), rgb (M,3)."""
        pe = self._encode_x(x)
        h = self._act(self.fc_in(pe))
        if self.tied_layers:
            for _ in range(self.n_layers - 1):
                z = self._act(self.fc_shared(h))
                h = h + z if self.skip_mode == "res" else z
        else:
            for i, fc in enumerate(self.fcs):
                if i == self.concat_idx - 1:
                    inp = torch.cat([h, pe], dim=-1)
                    h = self._act(fc(inp))
                else:
                    z = self._act(fc(h))
                    h = h + z if self.skip_mode == "res" else z

        if self.view_mode == "none":
            out = self.fc_out(h)
            raw_s = out[..., 0]
            rgb = torch.sigmoid(out[..., 1:])
        elif self.view_mode == "sh":
            out = self.fc_out(h)
            raw_s = out[..., 0]
            coeffs = out[..., 1:].view(*out.shape[:-1], 3, self.n_sh)
            b = sh_basis_torch(d, self.sh_deg)  # (..., n_sh)
            rgb = torch.sigmoid((coeffs * b.unsqueeze(-2)).sum(-1))
        else:
            raw_s = self.fc_sigma(h).squeeze(-1)
            feat = self.fc_feat(h)
            de = pos_enc_torch(d, self.L_dir, scale=math.pi)
            hd = self._act(self.fc_dir1(torch.cat([feat, de], dim=-1)))
            rgb = torch.sigmoid(self.fc_rgb(hd))

        if self.sigma_act == "softplus":
            sigma = F.softplus(raw_s)
        elif self.sigma_act == "relu":
            sigma = F.relu(raw_s)
        elif self.sigma_act == "exp":
            sigma = torch.exp(raw_s.clamp(-10.0, 5.0))
        else:
            raise ValueError(self.sigma_act)
        return sigma, rgb

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def vol_render(sigma, rgb, dt):
    """sigma: (R, N), rgb: (R, N, 3), dt: (R, N). Returns comp_rgb (R, 3), weights (R, N)."""
    s = sigma * dt
    cs = torch.cumsum(s, dim=-1)
    # T_i = exp(-cumsum_{<i} s_j)
    trans = torch.exp(-torch.cat([torch.zeros_like(cs[..., :1]), cs[..., :-1]], dim=-1))
    alpha = 1.0 - torch.exp(-s)
    w = trans * alpha
    comp = (w.unsqueeze(-1) * rgb).sum(dim=-2)
    return comp, w


def sample_pdf(bins, weights, N_samples, det=False):
    """Inverse-CDF importance sampling. bins: (R, N+1), weights: (R, N)."""
    weights = weights + 1e-5
    pdf = weights / weights.sum(dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)  # (R, N+1)

    if det:
        u = torch.linspace(0.0, 1.0, N_samples, device=bins.device, dtype=bins.dtype)
        u = u.expand(*cdf.shape[:-1], N_samples)
    else:
        u = torch.rand(*cdf.shape[:-1], N_samples, device=bins.device, dtype=bins.dtype)
    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.clamp(inds - 1, min=0)
    above = torch.clamp(inds, max=cdf.shape[-1] - 1)
    cdf_g0 = torch.gather(cdf, -1, below)
    cdf_g1 = torch.gather(cdf, -1, above)
    bins_g0 = torch.gather(bins, -1, below)
    bins_g1 = torch.gather(bins, -1, above)
    denom = cdf_g1 - cdf_g0
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g0) / denom
    samples = bins_g0 + t * (bins_g1 - bins_g0)
    return samples


def render_rays(model, ro, rd, tn, tf, N_c=32, N_f=0, jitter=True, ray_norm=None):
    """ro: (R,3), rd: (R,3) unnormalized, tn,tf: (R,). Returns rgb (R,3)."""
    R = ro.shape[0]
    device = ro.device
    if ray_norm is None:
        ray_norm = torch.norm(rd, dim=-1, keepdim=True)
    rd_unit = rd / ray_norm

    t_lin = torch.linspace(0.0, 1.0, N_c, device=device, dtype=ro.dtype)
    if jitter:
        u = torch.rand(R, N_c, device=device, dtype=ro.dtype)
        edges = torch.linspace(0.0, 1.0, N_c + 1, device=device, dtype=ro.dtype)
        t_frac = edges[:-1].unsqueeze(0) + u * (1.0 / N_c)
    else:
        t_frac = ((torch.arange(N_c, device=device, dtype=ro.dtype) + 0.5) / N_c).unsqueeze(0).expand(R, N_c)
    z_c = tn.unsqueeze(-1) + t_frac * (tf - tn).unsqueeze(-1)

    pts_c = ro.unsqueeze(1) + rd.unsqueeze(1) * z_c.unsqueeze(-1)  # (R, N_c, 3)
    dirs_c = rd_unit.unsqueeze(1).expand(-1, N_c, -1) if model.view_mode != "none" else None

    sig_c, rgb_c = model(pts_c.reshape(-1, 3), dirs_c.reshape(-1, 3) if dirs_c is not None else None)
    sig_c = sig_c.view(R, N_c)
    rgb_c = rgb_c.view(R, N_c, 3)

    # dt in unnormalized ray-t units (consistent with bmild tiny_nerf; ray_norm optional)
    dz_c = torch.cat([z_c[..., 1:] - z_c[..., :-1], (tf - z_c[..., -1]).unsqueeze(-1)], dim=-1)
    # Wait: use symmetric midpoint widths for accurate integration
    comp_c, w_c = vol_render(sig_c, rgb_c, dz_c * ray_norm)

    if N_f <= 0:
        return comp_c, comp_c

    # 2-pass coarse+fine using the same shared network
    z_mid = 0.5 * (z_c[..., 1:] + z_c[..., :-1])
    bins = torch.cat([tn.unsqueeze(-1), z_mid, tf.unsqueeze(-1)], dim=-1)
    with torch.no_grad():
        z_f = sample_pdf(bins, w_c.detach(), N_f, det=not jitter)
    z_all, _ = torch.sort(torch.cat([z_c, z_f], dim=-1), dim=-1)
    N_all = N_c + N_f

    pts_f = ro.unsqueeze(1) + rd.unsqueeze(1) * z_all.unsqueeze(-1)
    dirs_f = rd_unit.unsqueeze(1).expand(-1, N_all, -1) if model.view_mode != "none" else None
    sig_f, rgb_f = model(pts_f.reshape(-1, 3), dirs_f.reshape(-1, 3) if dirs_f is not None else None)
    sig_f = sig_f.view(R, N_all)
    rgb_f = rgb_f.view(R, N_all, 3)

    dz_f = torch.cat([z_all[..., 1:] - z_all[..., :-1], (tf - z_all[..., -1]).unsqueeze(-1)], dim=-1)
    comp_f, _ = vol_render(sig_f, rgb_f, dz_f * ray_norm)
    return comp_f, comp_c


def build_ray_dataset(images, poses, focal, view_indices):
    base_dirs = make_base_dirs(focal)
    ros, rds, tns, tfs, hits, rgbs = [], [], [], [], [], []
    for v in view_indices:
        R = poses[v, :3, :3]
        t = poses[v, :3, 3]
        rd = base_dirs @ R.T
        ro = np.broadcast_to(t, rd.shape).copy()
        tn, tf, hit = ray_aabb_intersect(ro, rd)
        ros.append(ro[hit])
        rds.append(rd[hit])
        tns.append(tn[hit])
        tfs.append(tf[hit])
        rgbs.append(images[v][hit])
    return (
        np.concatenate(ros, 0).astype(np.float32),
        np.concatenate(rds, 0).astype(np.float32),
        np.concatenate(tns, 0).astype(np.float32),
        np.concatenate(tfs, 0).astype(np.float32),
        np.concatenate(rgbs, 0).astype(np.float32),
    )


@torch.no_grad()
def eval_views(model, images, poses, focal, view_indices, device, N_c=32, N_f=0, chunk=2048):
    model.eval()
    base_dirs = make_base_dirs(focal)
    psnrs = []
    for v in view_indices:
        R = poses[v, :3, :3]
        t = poses[v, :3, 3]
        rd = base_dirs @ R.T
        ro = np.broadcast_to(t, rd.shape).copy()
        tn, tf, hit = ray_aabb_intersect(ro, rd)
        pred = np.zeros((100, 100, 3), dtype=np.float32)
        hi = np.where(hit)
        ro_h = torch.from_numpy(ro[hi]).to(device)
        rd_h = torch.from_numpy(rd[hi]).to(device)
        tn_h = torch.from_numpy(tn[hi]).to(device)
        tf_h = torch.from_numpy(tf[hi]).to(device)
        outs = []
        for s in range(0, len(ro_h), chunk):
            cf, _ = render_rays(
                model,
                ro_h[s:s + chunk],
                rd_h[s:s + chunk],
                tn_h[s:s + chunk],
                tf_h[s:s + chunk],
                N_c=N_c,
                N_f=N_f,
                jitter=False,
            )
            outs.append(cf.cpu().numpy())
        pred[hi] = np.concatenate(outs, 0)
        mse = float(np.mean((np.clip(pred, 0.0, 1.0) - images[v]) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-12)))
    model.train()
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs)), psnrs


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)
    images, poses, focal = load_train_npz()

    if args.val_views > 0:
        # Spread val views evenly across 0..99 or take last N
        if args.val_split == "last":
            val_idx = list(range(100 - args.val_views, 100))
        else:
            step = 100 // args.val_views
            val_idx = list(range(step // 2, 100, step))[:args.val_views]
        tr_idx = [i for i in range(100) if i not in set(val_idx)]
    else:
        tr_idx = list(range(100))
        val_idx = list(range(90, 100))  # only logged for train sanity when full

    print(f"Device={device} | train={len(tr_idx)} views | val={len(val_idx)} views (split={args.val_split})")
    ro_tr, rd_tr, tn_tr, tf_tr, rgb_tr = build_ray_dataset(images, poses, focal, tr_idx)
    n_rays = len(ro_tr)
    print(f"Total hitting rays in train split: {n_rays:,} ({n_rays / (len(tr_idx)*10000):.1%} of pixels)")

    # Keep tensors on CPU and slice -> move batch to MPS for minimal shared-GPU memory
    ro_t = torch.from_numpy(ro_tr).to(device)
    rd_t = torch.from_numpy(rd_tr).to(device)
    tn_t = torch.from_numpy(tn_tr).to(device)
    tf_t = torch.from_numpy(tf_tr).to(device)
    rgb_t = torch.from_numpy(rgb_tr).to(device)

    model = StudioMLP(
        H=args.H,
        n_layers=args.layers,
        L_pe=args.L_pe,
        pe_scale=args.pe_scale,
        act=args.act,
        skip_mode=args.skip,
        view_mode=args.view,
        L_dir=args.L_dir,
        dir_H=args.dir_H,
        sh_deg=args.sh_deg,
        sigma_act=args.sigma_act,
        siren_w0=args.siren_w0,
        use_iso_scale=not args.no_iso,
        tied_layers=args.tied,
    ).to(device)
    n_p = model.n_params()
    print(f"Model: H={args.H} L={args.layers} L_pe={args.L_pe} pe_s={args.pe_scale:.2f} act={args.act} "
          f"skip={args.skip} view={args.view} sh={args.sh_deg} L_dir={args.L_dir} sig={args.sigma_act} "
          f"tied={args.tied} | params={n_p:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    best_val = -1.0
    loss_ema = None
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_rays, (args.batch,), device=device)
        ro_b, rd_b, tn_b, tf_b, y_b = ro_t[idx], rd_t[idx], tn_t[idx], tf_t[idx], rgb_t[idx]

        pred_f, pred_c = render_rays(model, ro_b, rd_b, tn_b, tf_b, N_c=args.N_c, N_f=args.N_f, jitter=True)
        loss = F.mse_loss(pred_f, y_b)
        if args.N_f > 0:
            loss = loss + 0.5 * F.mse_loss(pred_c, y_b)
        if args.l1_w > 0:
            l1 = sum(p.abs().mean() for n, p in model.named_parameters() if "weight" in n)
            loss = loss + args.l1_w * l1

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        sched.step()

        lv = float(loss.detach().cpu())
        loss_ema = lv if loss_ema is None else 0.98 * loss_ema + 0.02 * lv

        if step % args.log_every == 0 or step == args.steps:
            el = time.time() - t0
            psnr_tr = -10.0 * math.log10(max(loss_ema, 1e-12))
            if args.val_views > 0:
                vm, vmin, vmax, _ = eval_views(
                    model, images, poses, focal, val_idx, device, N_c=args.eval_Nc, N_f=args.eval_Nf
                )
                flag = ""
                if vm > best_val:
                    best_val = vm
                    flag = " *BEST*"
                    torch.save({"state": model.state_dict(), "args": vars(args), "val_psnr": vm, "step": step},
                               out_dir / f"{args.name}_best.pt")
                print(f"[{step:5d}/{args.steps}] {el:6.1f}s | tr_ema={psnr_tr:5.2f} dB | "
                      f"val={vm:5.2f} dB (min {vmin:5.2f}, max {vmax:5.2f}) | lr={sched.get_last_lr()[0]:.2e}{flag}",
                      flush=True)
            else:
                print(f"[{step:5d}/{args.steps}] {el:6.1f}s | tr_ema={psnr_tr:5.2f} dB | lr={sched.get_last_lr()[0]:.2e}",
                      flush=True)

    torch.save({"state": model.state_dict(), "args": vars(args), "val_psnr": best_val, "step": args.steps},
               out_dir / f"{args.name}_last.pt")
    meta = {
        "name": args.name,
        "params": n_p,
        "best_val": best_val,
        "elapsed_s": time.time() - t0,
        "args": vars(args),
    }
    with open(out_dir / f"{args.name}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"DONE {args.name}: params={n_p:,}, best_val={best_val:.3f} dB, time={meta['elapsed_s']:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out_dir", default=str(ROOT / "experiments" / "hq_studio" / "ckpts"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_views", type=int, default=10)
    ap.add_argument("--val_split", default="last", choices=["last", "even"])
    ap.add_argument("--H", type=int, default=96)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--L_pe", type=int, default=6)
    ap.add_argument("--pe_scale", type=float, default=math.pi)
    ap.add_argument("--act", default="silu", choices=["relu", "silu", "gelu", "sin", "siren"])
    ap.add_argument("--skip", default="res", choices=["none", "res", "concat"])
    ap.add_argument("--view", default="none", choices=["none", "sh", "mlp"])
    ap.add_argument("--L_dir", type=int, default=2)
    ap.add_argument("--dir_H", type=int, default=32)
    ap.add_argument("--sh_deg", type=int, default=2)
    ap.add_argument("--sigma_act", default="softplus", choices=["softplus", "relu", "exp"])
    ap.add_argument("--siren_w0", type=float, default=12.0)
    ap.add_argument("--no_iso", action="store_true")
    ap.add_argument("--tied", action="store_true")
    ap.add_argument("--N_c", type=int, default=32)
    ap.add_argument("--N_f", type=int, default=0)
    ap.add_argument("--eval_Nc", type=int, default=48)
    ap.add_argument("--eval_Nf", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=3072)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--l1_w", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--log_every", type=int, default=1000)
    train(ap.parse_args())
