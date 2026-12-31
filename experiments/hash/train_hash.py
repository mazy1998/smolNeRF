"""Flexible trainer for tiny Instant-NGP spatial hash grids and compact voxel grids."""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BBOX_MIN = (-0.62, -1.12, -0.52)
BBOX_MAX = (0.62, 1.12, 1.02)
# Exact 1D color direction initialized from train_data.npz FG proportional fit
INIT_COLOR_VEC = (1.0, 0.865, 0.498)


def load_data(val_split=True):
    d = np.load("data/train_data.npz")
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    if val_split:
        return imgs[:90], poses[:90], imgs[90:], poses[90:], focal
    return imgs, poses, imgs[90:], poses[90:], focal


def make_rays(poses, focal, device):
    """Exact OpenGL unnormalized camera rays matching eval convention."""
    N = poses.shape[0]
    i, j = torch.meshgrid(
        torch.arange(100, device=device, dtype=torch.float32),
        torch.arange(100, device=device, dtype=torch.float32),
        indexing="xy",
    )
    dirs = torch.stack([(i - 50.0) / focal, -(j - 50.0) / focal, -torch.ones_like(i)], -1)  # (100,100,3)
    p = torch.tensor(poses, device=device, dtype=torch.float32)
    rays_d = torch.einsum("hwc,njc->nhwj", dirs, p[:, :3, :3])
    rays_o = p[:, :3, 3][:, None, None, :].expand(N, 100, 100, 3)
    return rays_o, rays_d


def ste_quant(x, levels, qmin, qmax):
    """Uniform fake quantization with straight-through estimator."""
    s = ((qmax - qmin) / max(levels - 1, 1)).clamp(min=1e-6) if torch.is_tensor(qmax) else max((qmax - qmin) / max(levels - 1, 1), 1e-6)
    xc = x.clamp(qmin, qmax)
    q = torch.round((xc - qmin) / s) * s + qmin
    return xc + (q - xc).detach()


def ste_quant_learned(x, levels):
    """Symmetric/asymmetric per-tensor dynamic range fake quant."""
    qmin = x.min().detach()
    qmax = x.max().detach()
    return ste_quant(x, levels, qmin, qmax)


class HashGridNeRF(nn.Module):
    def __init__(
        self,
        levels,  # list of (res_x, res_y, res_z, T) or (res, T)
        feat_dim=2,
        decoder="direct1d",
        hidden=8,
        sym=True,
        mode="hash",  # "hash" or "dense"
        out_color_dim=1,  # 1 (scaled color vec), 2 (2D palette), or 3 (RGB)
        act="relu",
    ):
        super().__init__()
        self.sym = sym
        self.mode = mode
        self.decoder = decoder
        self.feat_dim = feat_dim
        self.out_color_dim = out_color_dim
        self.act = act

        bmin = torch.tensor([0.0 if sym else BBOX_MIN[0], BBOX_MIN[1], BBOX_MIN[2]], dtype=torch.float32)
        bmax = torch.tensor([BBOX_MAX[0], BBOX_MAX[1], BBOX_MAX[2]], dtype=torch.float32)
        self.register_buffer("bmin", bmin)
        self.register_buffer("bmax", bmax)

        # Primes for XOR hash (small primes work fine and save bytes in source code!)
        self.primes = (1, 2654435761, 805459861)
        # Check: in numpy uint32/int64 XOR with smaller primes is fewer chars!
        self.primes = (1, 73856093, 19349663)

        self.parsed_levels = []
        self.tables = nn.ParameterList()
        total_in = 0
        for lv in levels:
            if len(lv) == 2:
                r, T = lv
                if sym:
                    res = (max(2, r // 2), r, r)
                else:
                    res = (r, r, r)
            else:
                rx, ry, rz, T = lv
                res = (rx, ry, rz)
            self.parsed_levels.append((res, T))
            if mode == "dense":
                # Dense grid of shape (rx*ry*rz, feat_dim)
                n_entries = res[0] * res[1] * res[2]
                tbl = nn.Parameter(torch.randn(n_entries, feat_dim) * 0.05)
            else:
                tbl = nn.Parameter(torch.randn(T, feat_dim) * 0.05)
            self.tables.append(tbl)
            total_in += feat_dim

        self.total_in = total_in
        out_dim = 1 + out_color_dim

        if decoder == "direct":
            assert total_in == out_dim, f"direct needs total_in={total_in} == out_dim={out_dim}"
            # Initialize density slightly positive so ReLU gets gradients everywhere!
            with torch.no_grad():
                self.tables[0][:, 0].uniform_(0.05, 0.25)
                self.tables[0][:, 1:].uniform_(-0.2, 0.2)
        elif decoder == "linear":
            self.lin = nn.Linear(total_in, out_dim)
            nn.init.zeros_(self.lin.bias)
            with torch.no_grad():
                self.lin.bias[0] = 0.2
        elif decoder == "mlp":
            self.fc1 = nn.Linear(total_in, hidden)
            self.fc2 = nn.Linear(hidden, out_dim)
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.fc2.bias)
            with torch.no_grad():
                self.fc2.bias[0] = 0.2
        elif decoder == "mlp_dir":
            # Add normalized pos as extra input? Keep simple first
            raise ValueError(decoder)
        elif decoder == "sep":
            # Separate tables: table 0 = density (F=1), table 1 = color (F=out_color_dim)
            pass
        else:
            raise ValueError(decoder)

        # Learnable color basis
        if out_color_dim == 1:
            self.color_basis = nn.Parameter(torch.tensor([[INIT_COLOR_VEC[0], INIT_COLOR_VEC[1], INIT_COLOR_VEC[2]]], dtype=torch.float32))
            self.color_bias = nn.Parameter(torch.zeros(3))
        elif out_color_dim == 2:
            # Initialize from PCA of train FG
            b = torch.tensor([
                [0.705, 0.630, 0.327],
                [-0.378, -0.057, 0.924],
            ], dtype=torch.float32)
            self.color_basis = nn.Parameter(b)
            self.color_bias = nn.Parameter(torch.tensor([0.53, 0.45, 0.27], dtype=torch.float32))
        else:
            self.color_basis = None
            self.color_bias = None

        # Precompute corner offsets
        offs = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=torch.long)
        self.register_buffer("offs", offs)

    def hash_idx(self, ix, iy, iz, res, T):
        if self.mode == "dense":
            return (ix * res[1] + iy) * res[2] + iz
        p1, p2, p3 = self.primes
        return ((ix * p1) ^ (iy * p2) ^ (iz * p3)) % T

    def sample_level(self, u, tbl, res, T, q_levels=0, q_mode="minmax", interp="tri"):
        """u in [0, 1]^3 shape (..., 3)."""
        if q_levels > 0:
            if q_mode == "minmax":
                t = ste_quant_learned(tbl, q_levels)
            elif q_mode == "per_ch":
                cols = [ste_quant_learned(tbl[:, c], q_levels) for c in range(tbl.shape[1])]
                t = torch.stack(cols, -1)
            elif q_mode == "abs":
                # Fixed symmetric range learned via soft max
                t = ste_quant(tbl, q_levels, -2.0, 2.0)
            else:
                t = tbl
        else:
            t = tbl

        rx, ry, rz = res
        scale = torch.tensor([rx - 1, ry - 1, rz - 1], device=u.device, dtype=u.dtype)
        g = u * scale
        if interp == "nn":
            gi = torch.round(g).long()
            ix = gi[..., 0].clamp(0, rx - 1)
            iy = gi[..., 1].clamp(0, ry - 1)
            iz = gi[..., 2].clamp(0, rz - 1)
            return t[self.hash_idx(ix, iy, iz, res, T)]

        g0 = torch.floor(g).long()
        g0 = torch.stack([
            g0[..., 0].clamp(0, rx - 2),
            g0[..., 1].clamp(0, ry - 2),
            g0[..., 2].clamp(0, rz - 2),
        ], -1)
        f = (g - g0.float()).clamp(0.0, 1.0)
        fx, fy, fz = f[..., 0:1], f[..., 1:2], f[..., 2:3]

        out = 0.0
        for c in range(8):
            ox, oy, oz = int(self.offs[c, 0]), int(self.offs[c, 1]), int(self.offs[c, 2])
            wx = fx if ox else (1.0 - fx)
            wy = fy if oy else (1.0 - fy)
            wz = fz if oz else (1.0 - fz)
            w = wx * wy * wz
            idx = self.hash_idx(g0[..., 0] + ox, g0[..., 1] + oy, g0[..., 2] + oz, res, T)
            out = out + w * t[idx]
        return out

    def query(self, pts, q_levels=0, q_mode="per_ch", interp="tri", separate_bias=True):
        """pts: (..., 3) world coords. Returns sigma (...,), rgb (..., 3)."""
        p = pts
        if self.sym:
            p = torch.stack([p[..., 0].abs(), p[..., 1], p[..., 2]], -1)
        u = (p - self.bmin) / (self.bmax - self.bmin)
        inside = ((u >= 0.0) & (u <= 1.0)).all(-1)
        uc = u.clamp(0.0, 1.0)

        if self.decoder == "sep":
            s_raw = self.sample_level(uc, self.tables[0], *self.parsed_levels[0], q_levels=q_levels, q_mode=q_mode, interp=interp)[..., 0]
            c_raw = self.sample_level(uc, self.tables[1], *self.parsed_levels[1], q_levels=q_levels, q_mode=q_mode, interp=interp)
            sigma = F.relu(s_raw)
            col_in = c_raw
        else:
            feats = [
                self.sample_level(uc, tbl, res, T, q_levels=q_levels, q_mode=q_mode, interp=interp)
                for tbl, (res, T) in zip(self.tables, self.parsed_levels)
            ]
            h = torch.cat(feats, -1)
            if self.decoder == "direct":
                raw = h
            elif self.decoder == "linear":
                raw = self.lin(h)
            elif self.decoder == "mlp":
                z = self.fc1(h)
                z = torch.sin(z) if self.act == "sin" else F.relu(z)
                raw = self.fc2(z)
            sigma = F.relu(raw[..., 0])
            col_in = raw[..., 1:]

        sigma = sigma * inside.float()
        if self.out_color_dim == 3:
            rgb = torch.sigmoid(col_in)
        elif self.out_color_dim == 1:
            # sig(col_in) * color_vec (with optional bias=0!)
            lum = torch.sigmoid(col_in)
            if separate_bias:
                rgb = (lum * self.color_basis + self.color_bias).clamp(0.0, 1.0)
            else:
                rgb = (lum * self.color_basis).clamp(0.0, 1.0)
        else:
            # 2D PCA color
            rgb = (col_in @ self.color_basis + self.color_bias).clamp(0.0, 1.0)
        return sigma, rgb

    def render_rays(self, ro, rd, n_samples=32, t0=2.4, t1=5.6, perturb=False, q_levels=0, q_mode="per_ch", interp="tri", zero_bias=False):
        B = ro.shape[0]
        ts = torch.linspace(t0, t1, n_samples, device=ro.device)
        if perturb:
            dt = (t1 - t0) / n_samples
            ts = ts + (torch.rand(B, n_samples, device=ro.device) - 0.5) * dt
            ts = ts.clamp(t0, t1)
        else:
            ts = ts[None, :].expand(B, n_samples)
        pts = ro[:, None, :] + ts[..., None] * rd[:, None, :]
        sigma, rgb = self.query(pts, q_levels=q_levels, q_mode=q_mode, interp=interp, separate_bias=not zero_bias)
        dt_step = (t1 - t0) / n_samples
        # Match exact numpy formula: w = -diff(exp(-cumsum(s,-1)), 1, -1, 1)
        s = sigma * dt_step
        T = torch.exp(-torch.cumsum(s, dim=-1))
        T_prev = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=-1)
        w = T_prev - T
        out = (w[..., None] * rgb).sum(dim=-2)
        return out


def eval_model(model, val_ro, val_rd, val_imgs, n_samples=32, t0=2.4, t1=5.6, q_levels=0, q_mode="per_ch", interp="tri", zero_bias=False):
    model.eval()
    psnrs = []
    with torch.no_grad():
        for i in range(len(val_imgs)):
            ro = val_ro[i].reshape(-1, 3)
            rd = val_rd[i].reshape(-1, 3)
            pred = model.render_rays(ro, rd, n_samples=n_samples, t0=t0, t1=t1, perturb=False, q_levels=q_levels, q_mode=q_mode, interp=interp, zero_bias=zero_bias)
            pred = pred.clamp(0.0, 1.0)
            gt = val_imgs[i].reshape(-1, 3)
            mse = float(((pred - gt) ** 2).mean().item())
            psnrs.append(-10.0 * math.log10(max(mse, 1e-12)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def parse_levels(s):
    # format: "8:128,16:256" or "6x12x10:720"
    out = []
    for part in s.split(","):
        res_s, t_s = part.split(":")
        T = int(t_s)
        if "x" in res_s:
            rx, ry, rz = [int(x) for x in res_s.split("x")]
            out.append((rx, ry, rz, T))
        else:
            out.append((int(res_s), T))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=str, default="8:128,16:256")
    ap.add_argument("--feat", type=int, default=2)
    ap.add_argument("--decoder", type=str, default="mlp")
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--out-color", type=int, default=1)
    ap.add_argument("--sym", action="store_true")
    ap.add_argument("--no-sym", action="store_true")
    ap.add_argument("--mode", type=str, default="hash")
    ap.add_argument("--act", type=str, default="relu")
    ap.add_argument("--interp", type=str, default="tri")
    ap.add_argument("--zero-bias", action="store_true")
    ap.add_argument("--q-levels", type=int, default=0)
    ap.add_argument("--q-mode", type=str, default="per_ch")
    ap.add_argument("--q-start", type=float, default=0.5, help="Fraction of steps before enabling QAT")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--full-train", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    sym = not args.no_sym

    tr_imgs, tr_poses, va_imgs, va_poses, focal = load_data(val_split=not args.full_train)
    tr_ro, tr_rd = make_rays(tr_poses, focal, device)
    va_ro, va_rd = make_rays(va_poses, focal, device)
    tr_imgs_t = torch.tensor(tr_imgs, device=device)
    va_imgs_t = torch.tensor(va_imgs, device=device)

    flat_ro = tr_ro.reshape(-1, 3)
    flat_rd = tr_rd.reshape(-1, 3)
    flat_gt = tr_imgs_t.reshape(-1, 3)
    n_rays = flat_ro.shape[0]

    levels = parse_levels(args.levels)
    model = HashGridNeRF(
        levels=levels,
        feat_dim=args.feat,
        decoder=args.decoder,
        hidden=args.hidden,
        sym=sym,
        mode=args.mode,
        out_color_dim=args.out_color,
        act=args.act,
    ).to(device)

    if args.zero_bias and model.color_bias is not None:
        model.color_bias.requires_grad_(False)
        model.color_bias.zero_()

    n_tbl_params = sum(p.numel() for p in model.tables.parameters())
    n_all_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    t_start = time.time()
    q_step = int(args.steps * args.q_start)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_rays, (args.bs,), device=device)
        ql = args.q_levels if (args.q_levels > 0 and step >= q_step) else 0
        pred = model.render_rays(
            flat_ro[idx], flat_rd[idx],
            n_samples=args.n_samples, perturb=True,
            q_levels=ql, q_mode=args.q_mode, interp=args.interp, zero_bias=args.zero_bias
        )
        loss = F.mse_loss(pred, flat_gt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            psnr_tr = -10.0 * math.log10(max(loss.item(), 1e-12))
            p_mean, p_min, p_max = eval_model(
                model, va_ro, va_rd, va_imgs_t, n_samples=args.n_samples,
                q_levels=ql, q_mode=args.q_mode, interp=args.interp, zero_bias=args.zero_bias
            )
            print(f"step {step:4d} | tr {psnr_tr:.2f} | val {p_mean:.2f} (min {p_min:.2f}, max {p_max:.2f}) | q={ql} | {time.time()-t_start:.1f}s")

    # Estimate theoretical base-91 data bytes
    q = args.q_levels if args.q_levels > 0 else 16
    bits_per_entry = math.log2(q)
    b91_bytes = n_tbl_params * bits_per_entry / math.log2(91)
    print(f"SUMMARY levels={args.levels} mode={args.mode} sym={sym} F={args.feat} dec={args.decoder} H={args.hidden} oc={args.out_color} q={args.q_levels} | tbl_params={n_tbl_params} all_params={n_all_params} | est_b91={b91_bytes:.0f}B | val={p_mean:.2f} dB")

    if args.save:
        torch.save({"state": model.state_dict(), "args": vars(args), "val_psnr": p_mean}, args.save)


if __name__ == "__main__":
    main()
