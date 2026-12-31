#!/usr/bin/env python3
"""Fast architecture & hyperparameter sweep for smolNeRF coordinate MLPs.
Trains strictly on data/train_data.npz (views 0..89 train, 90..99 val by default).
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_data(val_split=10, use_all=False):
    d = np.load("data/train_data.npz")
    imgs = d["images"].astype(np.float32)   # (100,100,100,3)
    poses = d["poses"].astype(np.float32)   # (100,4,4)
    focal = float(d["focal"])
    if use_all:
        return imgs, poses, imgs[-val_split:], poses[-val_split:], focal
    return imgs[:-val_split], poses[:-val_split], imgs[-val_split:], poses[-val_split:], focal


def make_ray_dirs(focal, H=100, W=100):
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    dirs = np.stack([(i - 50) / focal, -(j - 50) / focal, -np.ones_like(i)], -1).astype(np.float32)
    return dirs  # (100,100,3)


def precompute_rays(poses, focal, device):
    dirs = torch.from_numpy(make_ray_dirs(focal)).to(device)  # (100,100,3)
    poses_t = torch.from_numpy(poses).to(device)              # (V,4,4)
    R = poses_t[:, :3, :3]                                    # (V,3,3)
    ro = poses_t[:, :3, 3]                                    # (V,3)
    # rd[v] = dirs @ R[v].T
    rd = torch.einsum("ijc,vkc->vijk", dirs, R)               # (V,100,100,3)
    return ro, rd


# Tight visual hull normalization
BBOX_CTR = np.array([0.0, 0.0, 0.23], dtype=np.float32)
BBOX_RAD = np.array([0.65, 1.12, 0.78], dtype=np.float32)


def norm_pts(pts, mode="tight", sym="none"):
    if mode == "tight":
        c = torch.tensor(BBOX_CTR, device=pts.device, dtype=pts.dtype)
        r = torch.tensor(BBOX_RAD, device=pts.device, dtype=pts.dtype)
        x = (pts - c) / r
    elif mode == "cube":
        x = pts / 1.2
    elif mode == "none":
        x = pts
    else:
        raise ValueError(mode)

    if sym == "none":
        return x
    elif sym == "abs":
        # Center |x| in [-1, 1] for better SIREN/RFF dynamic range!
        return torch.cat([x[..., :1].abs() * 2.0 - 1.0, x[..., 1:]], -1)
    elif sym == "abs01":
        return torch.cat([x[..., :1].abs(), x[..., 1:]], -1)
    elif sym == "soft":
        # [2*|x|-1, y, z, x] -> lets network learn symmetry + tiny asymmetry
        return torch.cat([x[..., :1].abs() * 2.0 - 1.0, x[..., 1:], x[..., :1]], -1)
    else:
        raise ValueError(sym)


def make_rff_matrix(in_dim, k, scale, kind="det_sin", seed=0):
    if kind == "det_sin":
        # Formula-friendly isotropic projection: sin(arange(in*k) * c)
        idx = np.arange(in_dim * k, dtype=np.float32)
        B = np.sin(idx.reshape(in_dim, k) * 1.6180339 + 0.5) * scale
        return torch.from_numpy(B)
    elif kind == "det_cos_quad":
        idx = np.arange(in_dim * k, dtype=np.float32)
        B = np.cos(idx * idx * 0.73).reshape(in_dim, k) * scale
        return torch.from_numpy(B)
    elif kind == "axis_pe":
        # Axis-aligned positional encoding 2^l * x
        L = k // in_dim
        freqs = (2.0 ** np.arange(L, dtype=np.float32)) * (math.pi * 0.5 * scale)
        B = np.zeros((in_dim, in_dim * L), dtype=np.float32)
        for d in range(in_dim):
            for l in range(L):
                B[d, l * in_dim + d] = freqs[l]
        return torch.from_numpy(B)
    elif kind == "gauss":
        g = np.random.RandomState(seed)
        return torch.from_numpy(g.randn(in_dim, k).astype(np.float32) * scale)
    elif kind == "det_gold":
        # Golden-ratio quasi-random on sphere * multi-scale radius
        i = np.arange(k, dtype=np.float32)
        z = 1.0 - 2.0 * (i + 0.5) / k
        r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        th = 2.39996323 * i
        dirs = np.stack([r * np.cos(th), r * np.sin(th), z], 0)
        if in_dim > 3:
            extra = np.sin(np.arange(k, dtype=np.float32) * 7.1) * 0.5
            dirs = np.concatenate([dirs, extra[None]], 0)
        # Multi-scale radius
        m = (i + 1.0) / k
        B = dirs * (scale * (0.5 + 1.5 * m))
        return torch.from_numpy(B.astype(np.float32))
    else:
        raise ValueError(kind)


class TinyNeRF(nn.Module):
    def __init__(self, arch, H=16, L=2, R=8, K=12, w0=3.0, rff_kind="det_gold",
                 rff_scale=2.0, act="sin", sigma_act="relu", color_act="clip",
                 sym="none", norm="tight"):
        super().__init__()
        self.arch = arch
        self.H = H
        self.L = L
        self.w0 = w0
        self.act_name = act
        self.sigma_act = sigma_act
        self.color_act = color_act
        self.sym = sym
        self.norm = norm
        self.in_dim = 4 if sym == "soft" else 3

        if arch == "mlp":
            layers = [nn.Linear(self.in_dim, H)]
            for _ in range(L - 1):
                layers.append(nn.Linear(H, H))
            layers.append(nn.Linear(H, 4))
            self.layers = nn.ModuleList(layers)
            self._init_siren()

        elif arch == "mlp_skip":
            # Layer 2 receives [h, x]
            self.l0 = nn.Linear(self.in_dim, H)
            self.l1 = nn.Linear(H + self.in_dim, H)
            self.l_out = nn.Linear(H, 4)
            self.layers = nn.ModuleList([self.l0, self.l1, self.l_out])
            self._init_siren()

        elif arch == "mlp_res":
            layers = [nn.Linear(self.in_dim, H)]
            for _ in range(L - 1):
                layers.append(nn.Linear(H, H))
            layers.append(nn.Linear(H, 4))
            self.layers = nn.ModuleList(layers)
            self._init_siren()

        elif arch == "shared_rec":
            # Input-injected recurrent SIREN: h = sin(h@W + x@Win + b_t) repeated L times
            self.win = nn.Linear(self.in_dim, H, bias=False)
            self.wh = nn.Linear(H, H, bias=True)
            self.b_steps = nn.Parameter(torch.zeros(L - 1, H)) if L > 1 else None
            self.l_out = nn.Linear(H, 4)
            self._init_rec()

        elif arch == "shared_w":
            # First layer separate, hidden matrix W shared across L-1 steps with own bias
            self.l0 = nn.Linear(self.in_dim, H)
            self.wh = nn.Linear(H, H, bias=True)
            self.b_steps = nn.Parameter(torch.zeros(max(0, L - 2), H))
            self.l_out = nn.Linear(H, 4)
            with torch.no_grad():
                self.l0.weight.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
                self.l0.bias.uniform_(-1.0, 1.0)
                c = math.sqrt(6.0 / H) / w0
                self.wh.weight.uniform_(-c, c)
                self.wh.bias.zero_()
                nn.init.uniform_(self.l_out.weight, -c, c)
                self.l_out.bias.zero_()

        elif arch == "lowrank":
            # 3->H -> (H->R->H) * (L-1) -> 4
            self.l0 = nn.Linear(self.in_dim, H)
            self.us = nn.ModuleList([nn.Linear(H, R, bias=False) for _ in range(L - 1)])
            self.vs = nn.ModuleList([nn.Linear(R, H, bias=True) for _ in range(L - 1)])
            self.l_out = nn.Linear(H, 4)
            with torch.no_grad():
                self.l0.weight.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
                self.l0.bias.zero_()
                for u, v in zip(self.us, self.vs):
                    u.weight.uniform_(-math.sqrt(3.0 / H), math.sqrt(3.0 / H))
                    c = math.sqrt(6.0 / R) / w0
                    v.weight.uniform_(-c, c)
                    v.bias.zero_()
                c = math.sqrt(6.0 / H) / w0
                self.l_out.weight.uniform_(-c, c)
                self.l_out.bias.zero_()

        elif arch == "rff":
            B = make_rff_matrix(self.in_dim, K, rff_scale, rff_kind)
            self.register_buffer("B", B)
            feat_dim = 2 * K
            layers = [nn.Linear(feat_dim, H)]
            for _ in range(L - 1):
                layers.append(nn.Linear(H, H))
            layers.append(nn.Linear(H, 4))
            self.layers = nn.ModuleList(layers)
            for m in self.layers:
                nn.init.kaiming_uniform_(m.weight, a=0.2)
                nn.init.zeros_(m.bias)

        elif arch == "rff_lin":
            # RFF -> H -> 4 (single hidden layer!)
            B = make_rff_matrix(self.in_dim, K, rff_scale, rff_kind)
            self.register_buffer("B", B)
            self.layers = nn.ModuleList([nn.Linear(2 * K, H), nn.Linear(H, 4)])
            for m in self.layers:
                nn.init.kaiming_uniform_(m.weight, a=0.2)
                nn.init.zeros_(m.bias)

        elif arch == "siren_rff":
            # Hybrid: first layer input is [x, sin(x@B)] or just sin(x@B) into SIREN!
            B = make_rff_matrix(self.in_dim, K, rff_scale, rff_kind)
            self.register_buffer("B", B)
            layers = [nn.Linear(2 * K, H)]
            for _ in range(L - 1):
                layers.append(nn.Linear(H, H))
            layers.append(nn.Linear(H, 4))
            self.layers = nn.ModuleList(layers)
            self._init_siren()

        elif arch == "siren_split":
            # Shared trunk 3->H->H, density head H->1, color head (H->H2->3 or H->3)
            self.l0 = nn.Linear(self.in_dim, H)
            self.l1 = nn.Linear(H, H)
            self.ls = nn.Linear(H, 1)
            self.lc = nn.Linear(H, 3)
            self.layers = nn.ModuleList([self.l0, self.l1, self.ls, self.lc])
            self._init_siren()

        elif arch == "siren_lowd_color":
            # Separate tiny density (3->H->H->1) and tiny color (H->R->3)
            self.l0 = nn.Linear(self.in_dim, H)
            self.l1 = nn.Linear(H, H)
            self.l2 = nn.Linear(H, 1)
            self.lc1 = nn.Linear(H, R)
            self.lc2 = nn.Linear(R, 3)
            self.layers = nn.ModuleList([self.l0, self.l1, self.l2, self.lc1, self.lc2])
            self._init_siren()

        else:
            raise ValueError(arch)

        # Initialize density bias slightly negative so initial object is sparse/transparent
        with torch.no_grad():
            if hasattr(self, "layers"):
                self.layers[-1].bias[0] = -1.0 if sigma_act in ("relu", "softplus") else -2.0
            elif hasattr(self, "l_out"):
                self.l_out.bias[0] = -1.0 if sigma_act in ("relu", "softplus") else -2.0

    def _init_siren(self):
        with torch.no_grad():
            for i, m in enumerate(self.layers):
                n = m.in_features
                if i == 0:
                    m.weight.uniform_(-1.0 / n, 1.0 / n)
                else:
                    c = math.sqrt(6.0 / n) / self.w0
                    m.weight.uniform_(-c, c)
                m.bias.zero_()

    def _init_rec(self):
        with torch.no_grad():
            self.win.weight.uniform_(-1.0 / self.in_dim, 1.0 / self.in_dim)
            c = math.sqrt(6.0 / self.H) / self.w0
            self.wh.weight.uniform_(-c, c)
            self.wh.bias.zero_()
            self.l_out.weight.uniform_(-c, c)
            self.l_out.bias.zero_()

    def _act(self, z, first=False):
        if self.act_name == "sin":
            return torch.sin(self.w0 * z)
        elif self.act_name == "sin_first":
            return torch.sin(self.w0 * z) if first else torch.sin(z)
        elif self.act_name == "relu":
            return F.relu(z)
        elif self.act_name == "silu":
            return F.silu(z)
        elif self.act_name == "gelu":
            return F.gelu(z)
        elif self.act_name == "tanh":
            return torch.tanh(z)
        elif self.act_name == "lrelu":
            return F.leaky_relu(z, 0.2)
        elif self.act_name == "sin_relu":
            return torch.sin(self.w0 * z) if first else F.relu(z)
        else:
            raise ValueError(self.act_name)

    def forward(self, pts):
        x = norm_pts(pts, self.norm, self.sym)
        if self.arch == "mlp":
            h = self._act(self.layers[0](x), first=True)
            for l in self.layers[1:-1]:
                h = self._act(l(h))
            out = self.layers[-1](h)
        elif self.arch == "mlp_skip":
            h = self._act(self.l0(x), first=True)
            h = self._act(self.l1(torch.cat([h, x], -1)))
            out = self.l_out(h)
        elif self.arch == "mlp_res":
            h = self._act(self.layers[0](x), first=True)
            for l in self.layers[1:-1]:
                h = h + self._act(l(h))
            out = self.layers[-1](h)
        elif self.arch == "shared_rec":
            xin = self.win(x)
            h = self._act(xin, first=True)
            for t in range(self.L - 1):
                h = self._act(self.wh(h) + xin + self.b_steps[t])
            out = self.l_out(h)
        elif self.arch == "shared_w":
            h = self._act(self.l0(x), first=True)
            h = self._act(self.wh(h))
            for t in range(self.L - 2):
                h = self._act(F.linear(h, self.wh.weight, self.b_steps[t]))
            out = self.l_out(h)
        elif self.arch == "lowrank":
            h = self._act(self.l0(x), first=True)
            for u, v in zip(self.us, self.vs):
                h = h + self._act(v(u(h)))
            out = self.l_out(h)
        elif self.arch in ("rff", "rff_lin", "siren_rff"):
            p = x @ self.B
            h = torch.cat([torch.sin(p), torch.cos(p)], -1)
            for i, l in enumerate(self.layers[:-1]):
                h = self._act(l(h), first=(i == 0))
            out = self.layers[-1](h)
        elif self.arch == "siren_split":
            h = self._act(self.l0(x), first=True)
            h = self._act(self.l1(h))
            out = torch.cat([self.ls(h), self.lc(h)], -1)
        elif self.arch == "siren_lowd_color":
            h = self._act(self.l0(x), first=True)
            h = self._act(self.l1(h))
            s = self.l2(h)
            c = self.lc2(self._act(self.lc1(h)))
            out = torch.cat([s, c], -1)
        else:
            raise ValueError(self.arch)

        raw_s = out[..., 0]
        raw_c = out[..., 1:]
        if self.sigma_act == "relu":
            s = F.relu(raw_s)
        elif self.sigma_act == "softplus":
            s = F.softplus(raw_s)
        elif self.sigma_act == "exp":
            s = torch.exp(torch.clamp(raw_s, -10.0, 5.0))
        elif self.sigma_act == "sigmoid":
            a = torch.sigmoid(raw_s)
            T = torch.cumprod(1.0 - a, -1)
            T_prev = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], -1)
            w = T_prev * a
            c = torch.sigmoid(raw_c) if self.color_act == "sigmoid" else torch.clamp(raw_c, 0.0, 1.0)
            return (w[..., None] * c).sum(-2)
        else:
            raise ValueError(self.sigma_act)

        if self.color_act == "sigmoid":
            c = torch.sigmoid(raw_c)
        elif self.color_act == "clip":
            c = raw_c  # clamp at end or inside; during training raw_c or clamp
        elif self.color_act == "clip_in":
            c = torch.clamp(raw_c, 0.0, 1.0)
        else:
            raise ValueError(self.color_act)

        # Exact NeRF volume rendering (black background)
        # T_k = exp(-cumsum(s))
        cs = torch.cumsum(s, -1)
        T = torch.exp(-cs)
        T_prev = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], -1)
        w = T_prev - T
        return (w[..., None] * c).sum(-2)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def render_views(model, ro, rd, near, far, n_samples, chunk=2500):
    V = ro.shape[0]
    t = torch.linspace(near, far, n_samples, device=ro.device)
    preds = []
    with torch.no_grad():
        for v in range(V):
            rd_v = rd[v].reshape(-1, 3)
            ro_v = ro[v]
            out_v = []
            for s in range(0, 10000, chunk):
                pts = ro_v + t[None, :, None] * rd_v[s:s+chunk, None, :]
                out_v.append(model(pts))
            preds.append(torch.cat(out_v, 0).reshape(100, 100, 3))
    return torch.stack(preds, 0)


def eval_psnr(preds, gt):
    preds_c = torch.clamp(preds, 0.0, 1.0)
    mse = ((preds_c - gt) ** 2).mean(dim=(1, 2, 3))
    psnr = -10.0 * torch.log10(mse.clamp(min=1e-10))
    return float(psnr.mean()), float(psnr.min()), float(psnr.max())


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    tr_imgs, tr_poses, va_imgs, va_poses, focal = load_data(args.val_split, args.use_all)
    tr_ro, tr_rd = precompute_rays(tr_poses, focal, device)
    va_ro, va_rd = precompute_rays(va_poses, focal, device)
    tr_gt = torch.from_numpy(tr_imgs).to(device)
    va_gt = torch.from_numpy(va_imgs).to(device)

    model = TinyNeRF(
        arch=args.arch, H=args.H, L=args.L, R=args.R, K=args.K,
        w0=args.w0, rff_kind=args.rff_kind, rff_scale=args.rff_scale,
        act=args.act, sigma_act=args.sigma_act, color_act=args.color_act,
        sym=args.sym, norm=args.norm,
    ).to(device)

    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    V = tr_gt.shape[0]
    B = args.batch_rays
    # Flatten rays for super-fast random sampling
    ro_flat = tr_ro[:, None, None, :].expand(V, 100, 100, 3).reshape(-1, 3)
    rd_flat = tr_rd.reshape(-1, 3)
    gt_flat = tr_gt.reshape(-1, 3)
    M = ro_flat.shape[0]

    t_lin = torch.linspace(args.near, args.far, args.N, device=device)
    dt = (args.far - args.near) / (args.N - 1) if args.N > 1 else 0.0

    t0 = time.time()
    best_psnr = -1.0
    best_state = None
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, M, (B,), device=device)
        ro_b = ro_flat[idx]
        rd_b = rd_flat[idx]
        gt_b = gt_flat[idx]

        # Stratified jitter during training
        if args.jitter:
            t_j = t_lin[None, :] + (torch.rand(B, args.N, device=device) - 0.5) * dt
            pts = ro_b[:, None, :] + t_j[:, :, None] * rd_b[:, None, :]
        else:
            pts = ro_b[:, None, :] + t_lin[None, :, None] * rd_b[:, None, :]

        pred = model(pts)
        loss = F.mse_loss(pred, gt_b)
        if args.sym == "soft" and args.asym_l1 > 0:
            # Penalize the x (asymmetry) column in the first layer
            if hasattr(model, "layers"):
                loss = loss + args.asym_l1 * model.layers[0].weight[:, 3].abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            preds = render_views(model, va_ro, va_rd, args.near, args.far, args.N)
            pm, pmin, pmax = eval_psnr(preds, va_gt)
            if pm > best_psnr:
                best_psnr = pm
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if args.verbose:
                print(f"step {step:5d}/{args.steps} | loss {loss.item():.5f} | val {pm:.2f} (min {pmin:.2f}) | {time.time()-t0:.1f}s")

    elapsed = time.time() - t0
    print(
        f"RESULT arch={args.arch} H={args.H} L={args.L} R={args.R} K={args.K} act={args.act} "
        f"w0={args.w0} sig={args.sigma_act} col={args.color_act} sym={args.sym} N={args.N} "
        f"params={n_params} val_best={best_psnr:.2f} dB time={elapsed:.1f}s"
    )
    if args.save and best_state is not None:
        torch.save({"state": best_state, "args": vars(args), "params": n_params, "val_psnr": best_psnr}, args.save)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="mlp")
    p.add_argument("--H", type=int, default=16)
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--R", type=int, default=8)
    p.add_argument("--K", type=int, default=12)
    p.add_argument("--w0", type=float, default=3.0)
    p.add_argument("--rff_kind", default="det_gold")
    p.add_argument("--rff_scale", type=float, default=2.0)
    p.add_argument("--act", default="sin")
    p.add_argument("--sigma_act", default="softplus")
    p.add_argument("--color_act", default="sigmoid")
    p.add_argument("--sym", default="none")
    p.add_argument("--norm", default="tight")
    p.add_argument("--near", type=float, default=2.75)
    p.add_argument("--far", type=float, default=5.45)
    p.add_argument("--N", type=int, default=32)
    p.add_argument("--batch_rays", type=int, default=2048)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--jitter", action="store_true")
    p.add_argument("--asym_l1", type=float, default=0.0)
    p.add_argument("--val_split", type=int, default=10)
    p.add_argument("--use_all", action="store_true")
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--save", default="")
    train(p.parse_args())
