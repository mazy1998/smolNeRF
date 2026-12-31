"""Fast pure-coordinate-MLP NeRF ablation script on train_data.npz ONLY.
Splits train_data.npz into train (0..89) and val (90..99) by default.
Never reads tiny_nerf_data.npz.
"""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_PATH = Path("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
# Conservative tight bbox from visual hull analysis
BMIN = np.array([-0.68, -1.18, -0.60], dtype=np.float32)
BMAX = np.array([0.68, 1.20, 1.05], dtype=np.float32)
BCENTER = 0.5 * (BMIN + BMAX)
BHALF = 0.5 * (BMAX - BMIN)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_rays(use_all=False, val_views=None):
    d = np.load(TRAIN_PATH)
    imgs = d["images"].astype(np.float32)  # (100, 100, 100, 3)
    poses = d["poses"].astype(np.float32)  # (100, 4, 4)
    focal = float(d["focal"])

    i, j = np.meshgrid(np.arange(100, dtype=np.float32), np.arange(100, dtype=np.float32), indexing="xy")
    dirs_cam = np.stack([(i - 50.0) / focal, -(j - 50.0) / focal, -np.ones_like(i)], -1)  # (100, 100, 3)

    rays_o = np.broadcast_to(poses[:, None, None, :3, 3], (100, 100, 100, 3)).copy()
    rays_d = np.einsum("hwc,vnc->vhwn", dirs_cam, poses[:, :3, :3]).astype(np.float32) if False else \
             np.matmul(dirs_cam[None], np.swapaxes(poses[:, :3, :3], -1, -2)[:, None]).astype(np.float32)

    if use_all:
        tr_idx = np.arange(100)
        va_idx = np.arange(90, 100)  # only for monitoring
    else:
        if val_views is None:
            # Spread validation evenly across indices (every 10th view) for representative eval
            va_idx = np.arange(5, 100, 10)
        else:
            va_idx = np.array(val_views)
        tr_idx = np.setdiff1d(np.arange(100), va_idx)

    return imgs, rays_o, rays_d, tr_idx, va_idx, poses, focal


def ray_aabb(o, d, bmin, bmax, t_min_clip=0.0):
    inv = 1.0 / torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), d)
    t0 = (bmin - o) * inv
    t1 = (bmax - o) * inv
    tn = torch.minimum(t0, t1).amax(dim=-1).clamp(min=t_min_clip)
    tf = torch.maximum(t0, t1).amin(dim=-1)
    hit = tf > tn + 1e-4
    return tn, tf, hit


def pos_enc(x, L):
    # x: (..., 3) in [-1, 1]
    out = [x]
    for k in range(L):
        freq = (2.0 ** k) * math.pi
        out.append(torch.sin(freq * x))
        out.append(torch.cos(freq * x))
    return torch.cat(out, dim=-1)


class PureNeRF(nn.Module):
    def __init__(self, arch="pe_silu", H=48, depth=4, L_pe=6, F_lff=32, H_c=16,
                 view_mode="mlp", act="silu", skip_at=2, omega0=10.0, omega_h=1.0,
                 sigma_act="exp", norm_coords=True):
        super().__init__()
        self.arch = arch
        self.H = H
        self.depth = depth
        self.L_pe = L_pe
        self.F_lff = F_lff
        self.H_c = H_c
        self.view_mode = view_mode
        self.act_name = act
        self.skip_at = skip_at
        self.omega0 = omega0
        self.omega_h = omega_h
        self.sigma_act = sigma_act
        self.norm_coords = norm_coords

        if norm_coords:
            self.register_buffer("bcenter", torch.tensor(BCENTER, dtype=torch.float32))
            self.register_buffer("bhalf", torch.tensor(BHALF, dtype=torch.float32))

        if arch == "pe":
            in_dim = 3 + 6 * L_pe
        elif arch == "pe_nof":
            in_dim = 6 * L_pe
        elif arch == "lff":
            # Learned Fourier Features: 3 -> F_lff -> [sin, cos] (+ raw x?)
            self.B = nn.Linear(3, F_lff, bias=True)
            nn.init.normal_(self.B.weight, 0.0, 2.5)
            nn.init.zeros_(self.B.bias)
            in_dim = 2 * F_lff
        elif arch == "lff_x":
            self.B = nn.Linear(3, F_lff, bias=True)
            nn.init.normal_(self.B.weight, 0.0, 2.5)
            nn.init.zeros_(self.B.bias)
            in_dim = 2 * F_lff + 3
        elif arch == "lff_sin":
            self.B = nn.Linear(3, F_lff, bias=True)
            nn.init.normal_(self.B.weight, 0.0, 2.5)
            nn.init.uniform_(self.B.bias, -math.pi, math.pi)
            in_dim = F_lff
        elif arch == "siren":
            in_dim = 3
        elif arch == "finer":
            in_dim = 3
        else:
            raise ValueError(arch)

        self.in_dim = in_dim
        self.layers = nn.ModuleList()
        for l in range(depth):
            di = in_dim if l == 0 else (H + in_dim if l == skip_at else H)
            lin = nn.Linear(di, H)
            if arch in ("siren", "finer"):
                if l == 0:
                    nn.init.uniform_(lin.weight, -1.0 / di, 1.0 / di)
                else:
                    c = math.sqrt(6.0 / di) / omega_h
                    nn.init.uniform_(lin.weight, -c, c)
                nn.init.zeros_(lin.bias)
            self.layers.append(lin)

        # Density + Color head
        if view_mode == "none":
            self.head = nn.Linear(H, 4)
        elif view_mode == "lin_d":
            # sigma(1) + rgb_base(3) from h, plus linear view term d -> rgb(3)
            self.head = nn.Linear(H, 4)
            self.d_lin = nn.Linear(3, 3, bias=False)
            nn.init.zeros_(self.d_lin.weight)
        elif view_mode == "mlp":
            self.sigma_head = nn.Linear(H, 1)
            self.feat_head = nn.Linear(H, H_c)
            self.rgb_l1 = nn.Linear(H_c + 3, H_c)
            self.rgb_l2 = nn.Linear(H_c, 3)
        elif view_mode == "mlp_direct":
            # skip feat_head, feed H + 3 directly into H_c -> 3
            self.sigma_head = nn.Linear(H, 1)
            self.rgb_l1 = nn.Linear(H + 3, H_c)
            self.rgb_l2 = nn.Linear(H_c, 3)
        elif view_mode == "mlp_1layer":
            self.head = nn.Linear(H, 4)
            self.rgb_d = nn.Linear(3, 3, bias=False)
        elif view_mode == "sh2_lin":
            # d (3) + quadratic dir features (6) -> rgb (3)
            self.head = nn.Linear(H, 4)
            self.d_lin = nn.Linear(9, 3, bias=False)
            nn.init.zeros_(self.d_lin.weight)
        elif view_mode == "feat_dot":
            # sigma(1) + rgb(3) + mod(3) from h, dot with d!
            self.head = nn.Linear(H, 1 + 3 + 9)
        elif view_mode == "l1_dir":
            # Direct tiny color branch from h (no extra bottleneck): h + d -> 3? No, linear!
            # Wait: linear h + d is same as lin_d. Let's do: h->sigma(1)+rgb0(3)+feat(3); [feat,d]->rgb?
            self.sigma_head = nn.Linear(H, 1)
            self.rgb_l1 = nn.Linear(H + 3, H_c)
            self.rgb_l2 = nn.Linear(H_c, 3)
        else:
            raise ValueError(view_mode)

        # Initialize density bias slightly negative for clean empty space
        if hasattr(self, "sigma_head"):
            nn.init.constant_(self.sigma_head.bias, -1.5 if sigma_act == "exp" else -1.0)
        elif hasattr(self, "head"):
            with torch.no_grad():
                self.head.bias[0] = -1.5 if sigma_act == "exp" else -1.0

    def act(self, z, layer_idx=0):
        if self.arch == "siren":
            w = self.omega0 if layer_idx == 0 else self.omega_h
            return torch.sin(w * z)
        if self.arch == "finer":
            w = self.omega0 if layer_idx == 0 else self.omega_h
            scale = (z.abs().detach() + 1.0)
            return torch.sin(w * scale * z)
        if self.act_name == "silu":
            return F.silu(z)
        if self.act_name == "relu":
            return F.relu(z)
        if self.act_name == "sin":
            return torch.sin(z)
        if self.act_name == "gelu":
            return F.gelu(z)
        if self.act_name == "tanh":
            return torch.tanh(z)
        raise ValueError(self.act_name)

    def encode(self, x):
        if self.norm_coords:
            x = (x - self.bcenter) / self.bhalf
        if self.arch == "pe":
            return pos_enc(x, self.L_pe)
        if self.arch == "pe_nof":
            return pos_enc(x, self.L_pe)[..., 3:]
        if self.arch == "lff":
            z = self.B(x)
            return torch.cat([torch.sin(z), torch.cos(z)], dim=-1)
        if self.arch == "lff_x":
            z = self.B(x)
            return torch.cat([x, torch.sin(z), torch.cos(z)], dim=-1)
        if self.arch == "lff_sin":
            return torch.sin(self.B(x))
        return x

    def forward(self, x, d_unit):
        inp = self.encode(x)
        h = inp
        for l, lin in enumerate(self.layers):
            if l == self.skip_at and self.skip_at > 0:
                h = torch.cat([h, inp], dim=-1)
            h = self.act(lin(h), l)

        if self.view_mode == "none":
            out = self.head(h)
            raw_s, raw_c = out[..., 0], out[..., 1:]
        elif self.view_mode == "lin_d":
            out = self.head(h)
            raw_s, raw_c = out[..., 0], out[..., 1:] + self.d_lin(d_unit)
        elif self.view_mode == "sh2_lin":
            out = self.head(h)
            dx, dy, dz = d_unit[..., 0:1], d_unit[..., 1:2], d_unit[..., 2:3]
            d2 = torch.cat([d_unit, dx*dx, dy*dy, dz*dz, dx*dy, dx*dz, dy*dz], -1)
            raw_s, raw_c = out[..., 0], out[..., 1:] + self.d_lin(d2)
        elif self.view_mode == "feat_dot":
            out = self.head(h)
            raw_s = out[..., 0]
            base = out[..., 1:4]
            mod = out[..., 4:].view(*out.shape[:-1], 3, 3)
            raw_c = base + (mod * d_unit[..., None, :]).sum(-1)
        elif self.view_mode == "mlp":
            raw_s = self.sigma_head(h).squeeze(-1)
            feat = self.feat_head(h)
            ch = F.silu(self.rgb_l1(torch.cat([feat, d_unit], dim=-1)))
            raw_c = self.rgb_l2(ch)
        elif self.view_mode in ("mlp_direct", "l1_dir"):
            raw_s = self.sigma_head(h).squeeze(-1)
            ch = F.silu(self.rgb_l1(torch.cat([h, d_unit], dim=-1)))
            raw_c = self.rgb_l2(ch)
        else:
            raise ValueError(self.view_mode)

        if self.sigma_act == "exp":
            sigma = torch.exp(raw_s.clamp(-10.0, 5.0))
        elif self.sigma_act == "softplus":
            sigma = F.softplus(raw_s)
        elif self.sigma_act == "relu":
            sigma = F.relu(raw_s)
        else:
            raise ValueError(self.sigma_act)
        rgb = torch.sigmoid(raw_c)
        return sigma, rgb

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def render_rays(model, o, d, N=64, use_aabb=True, jitter=False, chunk=8192):
    # o, d: (R, 3) unnormalized d
    R = o.shape[0]
    device = o.device
    d_norm = torch.norm(d, dim=-1, keepdim=True)
    d_unit = d / d_norm

    out_rgb = torch.zeros((R, 3), dtype=torch.float32, device=device)

    if use_aabb:
        bmin = torch.tensor(BMIN, device=device)
        bmax = torch.tensor(BMAX, device=device)
        tn, tf, hit = ray_aabb(o, d, bmin, bmax, t_min_clip=0.5)
        if not hit.any():
            return out_rgb
        idx = torch.where(hit)[0]
    else:
        tn = torch.full((R,), 2.75, device=device)
        tf = torch.full((R,), 5.35, device=device)
        idx = torch.arange(R, device=device)

    for s in range(0, len(idx), chunk):
        bi = idx[s:s + chunk]
        bo = o[bi]
        bd = d[bi]
        bd_unit = d_unit[bi]
        btn = tn[bi, None]
        btf = tf[bi, None]
        dt = (btf - btn) / N
        bins = torch.arange(N, device=device, dtype=torch.float32)[None, :]
        if jitter:
            bins = bins + torch.rand((len(bi), N), device=device)
        else:
            bins = bins + 0.5
        t = btn + bins * dt  # (B, N)
        pts = bo[:, None, :] + bd[:, None, :] * t[:, :, None]  # (B, N, 3)
        du = bd_unit[:, None, :].expand_as(pts)

        # In AABB mode, all pts are inside; mask is just for safety if jittered
        sigma, rgb = model(pts, du)
        # Optical depth using unnormalized dt (Wait: let's use dt * d_norm for world-unit dt!)
        delta = dt * d_norm[bi]  # (B, 1) world units
        s_val = sigma * delta
        alpha = 1.0 - torch.exp(-s_val)
        cum = torch.cumsum(s_val, dim=-1)
        trans = torch.exp(-(cum - s_val))
        w = trans * alpha
        out_rgb[bi] = (w[:, :, None] * rgb).sum(dim=1)
    return out_rgb


@torch.no_grad()
def eval_views(model, imgs, rays_o, rays_d, idx, device, N=64, use_aabb=True):
    model.eval()
    psnrs = []
    for v in idx:
        o = torch.from_numpy(rays_o[v].reshape(-1, 3)).to(device)
        d = torch.from_numpy(rays_d[v].reshape(-1, 3)).to(device)
        gt = imgs[v]
        pred = render_rays(model, o, d, N=N, use_aabb=use_aabb, jitter=False, chunk=8192)
        pred = pred.reshape(100, 100, 3).clamp(0, 1).cpu().numpy()
        mse = float(np.mean((pred - gt) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="lff")
    ap.add_argument("--H", type=int, default=48)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--L_pe", type=int, default=6)
    ap.add_argument("--F_lff", type=int, default=32)
    ap.add_argument("--H_c", type=int, default=16)
    ap.add_argument("--view_mode", default="mlp_direct")
    ap.add_argument("--act", default="silu")
    ap.add_argument("--skip_at", type=int, default=0)
    ap.add_argument("--omega0", type=float, default=10.0)
    ap.add_argument("--omega_h", type=float, default=1.0)
    ap.add_argument("--sigma_act", default="exp")
    ap.add_argument("--N", type=int, default=48)
    ap.add_argument("--use_aabb", type=int, default=1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--use_all", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()

    imgs, rays_o, rays_d, tr_idx, va_idx, poses, focal = load_rays(use_all=bool(args.use_all))
    tr_o = torch.from_numpy(rays_o[tr_idx].reshape(-1, 3))
    tr_d = torch.from_numpy(rays_d[tr_idx].reshape(-1, 3))
    tr_c = torch.from_numpy(imgs[tr_idx].reshape(-1, 3))

    # Pre-filter to rays that hit the AABB if use_aabb (Wait: background rays outside AABB are already 0!)
    if args.use_aabb:
        tn, tf, hit = ray_aabb(tr_o, tr_d, torch.tensor(BMIN), torch.tensor(BMAX), t_min_clip=0.5)
        hit_o = tr_o[hit].to(device)
        hit_d = tr_d[hit].to(device)
        hit_c = tr_c[hit].to(device)
    else:
        hit_o = tr_o.to(device)
        hit_d = tr_d.to(device)
        hit_c = tr_c.to(device)
    n_rays = hit_o.shape[0]

    model = PureNeRF(
        arch=args.arch, H=args.H, depth=args.depth, L_pe=args.L_pe, F_lff=args.F_lff,
        H_c=args.H_c, view_mode=args.view_mode, act=args.act, skip_at=args.skip_at,
        omega0=args.omega0, omega_h=args.omega_h, sigma_act=args.sigma_act,
    ).to(device)
    n_params = model.n_params()
    print(f"Device={device} arch={args.arch} H={args.H} D={args.depth} skip={args.skip_at} "
          f"view={args.view_mode} act={args.act} sig={args.sigma_act} N={args.N} aabb={args.use_aabb} "
          f"params={n_params} hit_rays={n_rays}/{len(tr_o)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    t0 = time.time()
    best_val = -1.0
    for step in range(1, args.steps + 1):
        model.train()
        ri = torch.randint(0, n_rays, (args.batch,), device=device)
        pred = render_rays(model, hit_o[ri], hit_d[ri], N=args.N, use_aabb=bool(args.use_aabb),
                           jitter=True, chunk=args.batch)
        loss = F.mse_loss(pred, hit_c[ri])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 1000 == 0 or step == args.steps:
            va_mean, va_min, va_max = eval_views(model, imgs, rays_o, rays_d, va_idx, device,
                                                 N=args.N, use_aabb=bool(args.use_aabb))
            best_val = max(best_val, va_mean)
            tr_psnr = -10.0 * math.log10(max(loss.item(), 1e-10))
            print(f"  step {step:5d}/{args.steps} | {time.time()-t0:5.1f}s | "
                  f"tr {tr_psnr:.2f} | val {va_mean:.2f} (min {va_min:.2f}, max {va_max:.2f})", flush=True)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "args": vars(args), "n_params": n_params,
                    "val_psnr": va_mean}, args.save)


if __name__ == "__main__":
    main()
