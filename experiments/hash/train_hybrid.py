"""Hybrid geometry + color trainers:
1. Half-mirror coarse density grid (dense or 1-2 bit QAT) + tiny color field (hash / linear / low-res grid / MLP / poly).
2. Also tests direct RGB vs 1D luminance vs 2D PCA color.
3. Supports exact post-training quantization + RLE / base-91 byte counting!
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BBOX_MIN = (-0.62, -1.12, -0.52)
BBOX_MAX = (0.62, 1.12, 1.02)


def load_data(val_split=True):
    d = np.load("data/train_data.npz")
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    if val_split:
        return imgs[:90], poses[:90], imgs[90:], poses[90:], focal
    return imgs, poses, imgs[90:], poses[90:], focal


def make_rays(poses, focal, device):
    N = poses.shape[0]
    i, j = torch.meshgrid(
        torch.arange(100, device=device, dtype=torch.float32),
        torch.arange(100, device=device, dtype=torch.float32),
        indexing="xy",
    )
    dirs = torch.stack([(i - 50.0) / focal, -(j - 50.0) / focal, -torch.ones_like(i)], -1)
    p = torch.tensor(poses, device=device, dtype=torch.float32)
    rays_d = torch.einsum("hwc,njc->nhwj", dirs, p[:, :3, :3])
    rays_o = p[:, :3, 3][:, None, None, :].expand(N, 100, 100, 3)
    return rays_o, rays_d


def compute_visual_hull(imgs, poses, focal, res, bmin, bmax, thresh=0.01):
    """Exact visual hull mask on grid of shape res=(rx,ry,rz)."""
    rx, ry, rz = res
    xs = np.linspace(bmin[0], bmax[0], rx)
    ys = np.linspace(bmin[1], bmax[1], ry)
    zs = np.linspace(bmin[2], bmax[2], rz)
    g = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    occ = np.ones(len(g), dtype=bool)
    for i in range(len(poses)):
        p = poses[i]
        pc = (g - p[:3, 3]) @ p[:3, :3]
        px = 50.0 + focal * pc[:, 0] / (-pc[:, 2])
        py = 50.0 - focal * pc[:, 1] / (-pc[:, 2])
        ix = np.clip(np.round(px).astype(int), 0, 99)
        iy = np.clip(np.round(py).astype(int), 0, 99)
        in_b = (px >= 0) & (px < 100) & (py >= 0) & (py < 100)
        occ &= (in_b & (imgs[i, iy, ix].max(-1) > thresh)) | (~in_b)
    return occ.reshape(rx, ry, rz)


def rle_bits_cost(arr_flat):
    """Estimate bytes to encode a 1D integer array with simple run-length encoding in base-91."""
    vals = []
    runs = []
    cur = arr_flat[0]
    cnt = 1
    for x in arr_flat[1:]:
        if x == cur:
            cnt += 1
        else:
            vals.append(int(cur))
            runs.append(cnt)
            cur = x
            cnt = 1
    vals.append(int(cur))
    runs.append(cnt)
    # Count exact bits using 1 byte per run if max run <= 90, or split runs
    n_sym = len(set(arr_flat.tolist()))
    if n_sym == 2:
        # Binary alternating RLE! Only store run lengths (split > 90)
        r91 = 0
        for r in runs:
            while r > 90:
                r91 += 1
                r -= 90
            r91 += 1
        # Wait: can use escape for long runs: 0..89 for len 1..90, or variable length
        # Simple 2-sym: cap 85, 6 codes for +90*k? Actually just report raw r91 count!
        return len(runs), r91
    return len(runs), len(runs) * 2


def trilinear_sample(grid, u):
    """Pure PyTorch trilinear interp (MPS-friendly!). grid: (rx, ry, rz, C), u: (..., 3) in [0,1]."""
    rx, ry, rz, C = grid.shape
    gx = u[..., 0] * (rx - 1)
    gy = u[..., 1] * (ry - 1)
    gz = u[..., 2] * (rz - 1)
    ix = torch.floor(gx).long().clamp(0, rx - 2)
    iy = torch.floor(gy).long().clamp(0, ry - 2)
    iz = torch.floor(gz).long().clamp(0, rz - 2)
    fx = (gx - ix.float()).unsqueeze(-1)
    fy = (gy - iy.float()).unsqueeze(-1)
    fz = (gz - iz.float()).unsqueeze(-1)
    c000 = grid[ix, iy, iz]
    c001 = grid[ix, iy, iz + 1]
    c010 = grid[ix, iy + 1, iz]
    c011 = grid[ix, iy + 1, iz + 1]
    c100 = grid[ix + 1, iy, iz]
    c101 = grid[ix + 1, iy, iz + 1]
    c110 = grid[ix + 1, iy + 1, iz]
    c111 = grid[ix + 1, iy + 1, iz + 1]
    c00 = c000 * (1 - fz) + c001 * fz
    c01 = c010 * (1 - fz) + c011 * fz
    c10 = c100 * (1 - fz) + c101 * fz
    c11 = c110 * (1 - fz) + c111 * fz
    c0 = c00 * (1 - fy) + c01 * fy
    c1 = c10 * (1 - fy) + c11 * fy
    return c0 * (1 - fx) + c1 * fx


class HybridGrid(nn.Module):
    def __init__(self, d_res, c_type, c_res=(4, 8, 6), c_T=128, c_hidden=12, sym=True, out_color=1):
        super().__init__()
        self.sym = sym
        self.d_res = d_res
        self.c_type = c_type
        self.c_res = c_res
        self.c_T = c_T
        self.out_color = out_color
        self.register_buffer("bmin", torch.tensor([0.0 if sym else BBOX_MIN[0], BBOX_MIN[1], BBOX_MIN[2]]))
        self.register_buffer("bmax", torch.tensor(BBOX_MAX))

        rx, ry, rz = d_res
        self.density = nn.Parameter(torch.full((rx, ry, rz, 1), 0.2))

        if c_type == "grid":
            crx, cry, crz = c_res
            self.color_grid = nn.Parameter(torch.zeros(crx, cry, crz, out_color))
        elif c_type == "hash":
            self.color_tbl = nn.Parameter(torch.zeros(c_T, out_color))
            self.primes = (1, 73856093, 19349663)
        elif c_type == "mlp":
            self.fc1 = nn.Linear(3, c_hidden)
            self.fc2 = nn.Linear(c_hidden, out_color)
        elif c_type == "shared":
            self.color_grid = nn.Parameter(torch.zeros(rx, ry, rz, out_color))
        elif c_type == "poly":
            self.w = nn.Parameter(torch.zeros(10, out_color))
        elif c_type == "const":
            self.c0 = nn.Parameter(torch.zeros(out_color))

        if out_color == 1:
            self.color_vec = nn.Parameter(torch.tensor([1.0, 0.865, 0.498]))
        elif out_color == 2:
            self.color_mat = nn.Parameter(torch.tensor([[0.705, 0.630, 0.327], [-0.378, -0.057, 0.924]]))
            self.color_bias = nn.Parameter(torch.tensor([0.53, 0.45, 0.27]))

    def ste_q(self, x, levels, qmin=None, qmax=None):
        if levels <= 0:
            return x
        if qmin is None:
            qmin = x.min().detach()
        if qmax is None:
            qmax = x.max().detach()
        s = ((qmax - qmin) / max(levels - 1, 1)).clamp(min=1e-6)
        xc = x.clamp(qmin, qmax)
        q = torch.round((xc - qmin) / s) * s + qmin
        return xc + (q - xc).detach()

    def sample_hash(self, u, tbl):
        rx, ry, rz = self.c_res
        scale = torch.tensor([rx - 1, ry - 1, rz - 1], device=u.device, dtype=u.dtype)
        g = u * scale
        g0 = torch.floor(g).long()
        g0 = torch.stack([g0[..., 0].clamp(0, rx - 2), g0[..., 1].clamp(0, ry - 2), g0[..., 2].clamp(0, rz - 2)], -1)
        f = g - g0.float()
        fx, fy, fz = f[..., 0:1], f[..., 1:2], f[..., 2:3]
        p1, p2, p3 = self.primes
        out = 0.0
        for ox in (0, 1):
            wx = fx if ox else (1.0 - fx)
            for oy in (0, 1):
                wy = fy if oy else (1.0 - fy)
                for oz in (0, 1):
                    wz = fz if oz else (1.0 - fz)
                    idx = (((g0[..., 0] + ox) * p1) ^ ((g0[..., 1] + oy) * p2) ^ ((g0[..., 2] + oz) * p3)) % self.c_T
                    out = out + (wx * wy * wz) * tbl[idx]
        return out

    def render_rays(self, ro, rd, n_samples=32, t0=2.4, t1=5.6, perturb=False, qd=0, qc=0, bin_sigma=0.0):
        B = ro.shape[0]
        ts = torch.linspace(t0, t1, n_samples, device=ro.device)
        if perturb:
            dt = (t1 - t0) / n_samples
            ts = (ts + (torch.rand(B, n_samples, device=ro.device) - 0.5) * dt).clamp(t0, t1)
        else:
            ts = ts[None, :].expand(B, n_samples)
        pts = ro[:, None, :] + ts[..., None] * rd[:, None, :]  # (B, S, 3)
        p = torch.stack([pts[..., 0].abs(), pts[..., 1], pts[..., 2]], -1) if self.sym else pts
        u = (p - self.bmin) / (self.bmax - self.bmin)
        inside = ((u >= 0.0) & (u <= 1.0)).all(-1)
        uc = u.clamp(0.0, 1.0)

        if qd == 2:
            if bin_sigma > 0:
                occ_soft = torch.sigmoid(self.density * 4.0)
                occ_hard = (self.density > 0).float()
                d_grid = (occ_soft + (occ_hard - occ_soft).detach()) * bin_sigma
            else:
                d_grid = self.ste_q(F.relu(self.density), 2)
        elif qd > 2:
            d_grid = self.ste_q(F.relu(self.density), qd)
        else:
            d_grid = F.relu(self.density)

        sigma = trilinear_sample(d_grid, uc).squeeze(-1) * inside.float()

        if self.c_type in ("grid", "shared"):
            cg = self.ste_q(self.color_grid, qc) if qc > 0 else self.color_grid
            craw = trilinear_sample(cg, uc)
        elif self.c_type == "hash":
            tbl = self.ste_q(self.color_tbl, qc) if qc > 0 else self.color_tbl
            craw = self.sample_hash(uc, tbl)
        elif self.c_type == "mlp":
            h = torch.sin(self.fc1(uc * 2.0 - 1.0))
            craw = self.fc2(h)
        elif self.c_type == "poly":
            x, y, z = (uc * 2.0 - 1.0).unbind(-1)
            phi = torch.stack([torch.ones_like(x), x, y, z, x*x, y*y, z*z, x*y, x*z, y*z], -1)
            craw = phi @ self.w
        elif self.c_type == "const":
            craw = self.c0.view(1, 1, -1).expand(B, n_samples, -1)

        if self.out_color == 1:
            rgb = (torch.sigmoid(craw) * self.color_vec).clamp(0.0, 1.0)
        elif self.out_color == 2:
            rgb = (craw @ self.color_mat + self.color_bias).clamp(0.0, 1.0)
        else:
            rgb = torch.sigmoid(craw)

        dt_step = (t1 - t0) / n_samples
        s = sigma * dt_step
        T = torch.exp(-torch.cumsum(s, dim=-1))
        T_prev = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=-1)
        w = T_prev - T
        return (w[..., None] * rgb).sum(dim=-2)


def eval_model(model, va_ro, va_rd, va_imgs, n_samples=32, qd=0, qc=0, bin_sigma=0.0):
    model.eval()
    psnrs = []
    with torch.no_grad():
        for i in range(len(va_imgs)):
            pred = model.render_rays(va_ro[i].reshape(-1, 3), va_rd[i].reshape(-1, 3), n_samples=n_samples, qd=qd, qc=qc, bin_sigma=bin_sigma).clamp(0, 1)
            mse = float(((pred - va_imgs[i].reshape(-1, 3)) ** 2).mean().item())
            psnrs.append(-10.0 * math.log10(max(mse, 1e-12)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def parse_res(s):
    return tuple(int(x) for x in s.split("x"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-res", type=str, default="8x16x12")
    ap.add_argument("--c-type", type=str, default="grid")
    ap.add_argument("--c-res", type=str, default="6x12x8")
    ap.add_argument("--c-T", type=int, default=128)
    ap.add_argument("--c-hidden", type=int, default=12)
    ap.add_argument("--out-color", type=int, default=1)
    ap.add_argument("--no-sym", action="store_true")
    ap.add_argument("--qd", type=int, default=0)
    ap.add_argument("--qc", type=int, default=0)
    ap.add_argument("--bin-sigma", type=float, default=10.0)
    ap.add_argument("--q-start", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--full-train", action="store_true")
    ap.add_argument("--save", type=str, default="")
    ap.add_argument("--init-hull", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device)
    sym = not args.no_sym
    d_res = parse_res(args.d_res)
    c_res = parse_res(args.c_res)

    tr_imgs, tr_poses, va_imgs, va_poses, focal = load_data(val_split=not args.full_train)
    tr_ro, tr_rd = make_rays(tr_poses, focal, device)
    va_ro, va_rd = make_rays(va_poses, focal, device)
    flat_ro = tr_ro.reshape(-1, 3)
    flat_rd = tr_rd.reshape(-1, 3)
    flat_gt = torch.tensor(tr_imgs, device=device).reshape(-1, 3)
    va_imgs_t = torch.tensor(va_imgs, device=device)
    n_rays = flat_ro.shape[0]

    model = HybridGrid(d_res, args.c_type, c_res=c_res, c_T=args.c_T, c_hidden=args.c_hidden, sym=sym, out_color=args.out_color).to(device)
    if args.init_hull:
        bmin = (0.0 if sym else BBOX_MIN[0], BBOX_MIN[1], BBOX_MIN[2])
        hull = compute_visual_hull(tr_imgs, tr_poses, focal, d_res, bmin, BBOX_MAX)
        with torch.no_grad():
            model.density.data[..., 0] = torch.tensor(hull.astype(np.float32) * 4.0 - 2.0, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    t0 = time.time()
    q_step = int(args.steps * args.q_start)

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_rays, (args.bs,), device=device)
        qd = args.qd if (args.qd > 0 and step >= q_step) else 0
        qc = args.qc if (args.qc > 0 and step >= q_step) else 0
        pred = model.render_rays(flat_ro[idx], flat_rd[idx], n_samples=args.n_samples, perturb=True, qd=qd, qc=qc, bin_sigma=args.bin_sigma)
        loss = F.mse_loss(pred, flat_gt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            p_mean, p_min, p_max = eval_model(model, va_ro, va_rd, va_imgs_t, n_samples=args.n_samples, qd=qd, qc=qc, bin_sigma=args.bin_sigma)
            print(f"step {step:4d} | tr {-10*math.log10(max(loss.item(),1e-12)):.2f} | val {p_mean:.2f} (min {p_min:.2f}, max {p_max:.2f}) | q=({qd},{qc}) | {time.time()-t0:.1f}s", flush=True)

    # Stats on sparsity and RLE!
    with torch.no_grad():
        d_np = model.density.detach().cpu().numpy()[..., 0]
        if args.qd == 2:
            occ = (d_np > 0).astype(np.int32)
            runs, r91 = rle_bits_cost(occ.ravel())
            occ_pct = occ.mean() * 100
            raw_b91 = occ.size / math.log2(91)
            print(f"DENSITY binary: {occ.size} vox, {occ.sum()} occ ({occ_pct:.1f}%), raw_b91={raw_b91:.0f}B, rle_runs={runs}, rle_b91={r91}B", flush=True)
        elif args.qd > 2:
            d_rel = np.maximum(d_np, 0)
            s = d_rel.max() / (args.qd - 1)
            dq = np.round(d_rel / max(s, 1e-8)).astype(np.int32)
            runs, r91 = rle_bits_cost(dq.ravel())
            zero_pct = (dq == 0).mean() * 100
            raw_b91 = dq.size * math.log2(args.qd) / math.log2(91)
            print(f"DENSITY q={args.qd}: {dq.size} vox, {zero_pct:.1f}% zero, raw_b91={raw_b91:.0f}B, rle_runs={runs}", flush=True)
        if args.c_type == "grid":
            cn = model.color_grid.numel()
            cq = args.qc if args.qc > 0 else 8
            print(f"COLOR grid: {cn} params, raw_b91={cn * math.log2(cq) / math.log2(91):.0f}B", flush=True)
        elif args.c_type == "hash":
            cn = model.color_tbl.numel()
            cq = args.qc if args.qc > 0 else 8
            print(f"COLOR hash: {cn} params, raw_b91={cn * math.log2(cq) / math.log2(91):.0f}B", flush=True)
    if args.save:
        torch.save({"state": model.state_dict(), "args": vars(args), "val_psnr": p_mean}, args.save)


if __name__ == "__main__":
    main()
