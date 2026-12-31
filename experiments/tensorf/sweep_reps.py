"""Systematic head-to-head sweep of low-rank / spectral 3D representations on train_data.npz."""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BBOX_MIN, BBOX_MAX, load_train_val, precompute_rays_np,
    sample_points_aabb, volume_render, compute_psnr_batch,
)

# Uncentered rank-1/2 RGB basis computed from train views 0..89
def get_color_basis(imgs_np):
    fg = imgs_np[:90][imgs_np[:90].max(-1) > 0.01]
    _, _, vt = np.linalg.svd(fg, full_matrices=False)
    # ensure positive orientation for v1
    v1 = vt[0]
    if v1.sum() < 0:
        v1 = -v1
    v2 = vt[1]
    return v1.astype(np.float32), v2.astype(np.float32)


def norm_coords(pts, bmin, bmax):
    """Map world pts in [bmin, bmax] to [-1, 1]^3."""
    return 2.0 * (pts - bmin) / (bmax - bmin) - 1.0


def trilinear_sample(grid, coords, x_sym=False):
    """Pure PyTorch trilinear interpolation (MPS-native!).
    grid: (C, Nx, Ny, Nz). coords: (..., 3) in [-1, 1].
    """
    C, Nx, Ny, Nz = grid.shape
    orig_shape = coords.shape[:-1]
    c = coords.reshape(-1, 3)
    if x_sym:
        tx = c[:, 0].abs().clamp(0.0, 1.0) * (Nx - 1)
    else:
        tx = (c[:, 0] * 0.5 + 0.5).clamp(0.0, 1.0) * (Nx - 1)
    ty = (c[:, 1] * 0.5 + 0.5).clamp(0.0, 1.0) * (Ny - 1)
    tz = (c[:, 2] * 0.5 + 0.5).clamp(0.0, 1.0) * (Nz - 1)

    ix = tx.long().clamp(0, Nx - 2)
    iy = ty.long().clamp(0, Ny - 2)
    iz = tz.long().clamp(0, Nz - 2)
    fx = (tx - ix.float())[:, None]
    fy = (ty - iy.float())[:, None]
    fz = (tz - iz.float())[:, None]

    # flatten grid to (Nx*Ny*Nz, C)
    gf = grid.permute(1, 2, 3, 0).reshape(-1, C)
    sy = Nz
    sx = Ny * Nz
    base = ix * sx + iy * sy + iz

    c000 = gf[base]
    c001 = gf[base + 1]
    c010 = gf[base + sy]
    c011 = gf[base + sy + 1]
    c100 = gf[base + sx]
    c101 = gf[base + sx + 1]
    c110 = gf[base + sx + sy]
    c111 = gf[base + sx + sy + 1]

    c00 = c000 + (c001 - c000) * fz
    c01 = c010 + (c011 - c010) * fz
    c10 = c100 + (c101 - c100) * fz
    c11 = c110 + (c111 - c110) * fz
    c0 = c00 + (c01 - c00) * fy
    c1 = c10 + (c11 - c10) * fy
    out = c0 + (c1 - c0) * fx
    return out.reshape(*orig_shape, C)


def build_dct_mat(n_grid, n_freq, symmetric_half=False):
    """DCT/cosine basis matrix of shape (n_grid, n_freq).
    If symmetric_half=True, covers x in [0, 1] with even cosines cos(k*pi*x).
    Wait: for grid points aligned with corners: t in [0, 1].
    """
    if symmetric_half:
        t = torch.linspace(0, 1, n_grid)
        k = torch.arange(n_freq).float()
        # Even function of x centered at 0: cos(k * pi * |x|) where |x| in [0, 1]
        M = torch.cos(math.pi * t[:, None] * k[None, :])
    else:
        # Full [-1, 1] -> u in [0, 1], DCT-II-like
        t = torch.linspace(0.5 / n_grid, 1.0 - 0.5 / n_grid, n_grid)
        k = torch.arange(n_freq).float()
        M = torch.cos(math.pi * t[:, None] * k[None, :])
    return M


class Spectral3DDCT(nn.Module):
    """3D DCT spectral grid with ellipsoidal mode truncation, X-symmetry, rank-1 or rank-3 color."""
    def __init__(self, grid_res, kx, ky, kz, x_sym=True, color_mode="rank1",
                 v1=None, v2=None, ellip=True, device="cpu"):
        super().__init__()
        self.grid_res = grid_res  # (Nx, Ny, Nz)
        self.kx, self.ky, self.kz = kx, ky, kz
        self.x_sym = x_sym
        self.color_mode = color_mode
        nx, ny, nz = grid_res
        self.register_buffer("Mx", build_dct_mat(nx, kx, symmetric_half=x_sym))
        self.register_buffer("My", build_dct_mat(ny, ky, symmetric_half=False))
        self.register_buffer("Mz", build_dct_mat(nz, kz, symmetric_half=False))

        # Ellipsoidal mask in frequency space
        ix, iy, iz = torch.meshgrid(
            torch.arange(kx), torch.arange(ky), torch.arange(kz), indexing="ij"
        )
        if ellip:
            r2 = (ix / max(kx - 1e-6, 1)) ** 2 + (iy / max(ky - 1e-6, 1)) ** 2 + (iz / max(kz - 1e-6, 1)) ** 2
            mask = r2 <= 1.0
        else:
            mask = torch.ones((kx, ky, kz), dtype=torch.bool)
        self.register_buffer("mask", mask)
        self.n_modes = int(mask.sum().item())

        if color_mode == "rank1":
            self.n_ch = 2  # sigma, lum
        elif color_mode == "rank2":
            self.n_ch = 3  # sigma, lum1, lum2
        else:
            self.n_ch = 4  # sigma, r, g, b

        self.coeffs = nn.Parameter(torch.zeros(self.n_ch, self.n_modes))
        # Initialize DC slightly negative for sigma, mid for lum
        with torch.no_grad():
            self.coeffs[0, 0] = -1.0
        if v1 is not None:
            self.register_buffer("v1", torch.tensor(v1))
        if v2 is not None:
            self.register_buffer("v2", torch.tensor(v2))
        self.color_bias = nn.Parameter(torch.zeros(self.n_ch))

    def n_params(self):
        return self.n_ch * self.n_modes

    def build_grid(self):
        core = torch.zeros(self.n_ch, self.kx, self.ky, self.kz, device=self.coeffs.device)
        core[:, self.mask] = self.coeffs
        # contract: core (c,i,j,k) with Mx(x,i), My(y,j), Mz(z,k)
        g = torch.einsum("cijk,xi,yj,zk->cxyz", core, self.Mx, self.My, self.Mz)
        return g

    def forward(self, coords):
        g = self.build_grid()
        raw = trilinear_sample(g, coords, x_sym=self.x_sym)
        sigma = F.softplus(raw[..., 0])
        if self.color_mode == "rank1":
            lum = torch.sigmoid(raw[..., 1])
            rgb = torch.clamp(lum[..., None] * self.v1, 0.0, 1.0)
        elif self.color_mode == "rank2":
            lum = torch.sigmoid(raw[..., 1])
            chr_ = torch.tanh(raw[..., 2]) * 0.5
            rgb = torch.clamp(lum[..., None] * self.v1 + chr_[..., None] * self.v2, 0.0, 1.0)
        else:
            rgb = torch.sigmoid(raw[..., 1:4])
        return sigma, rgb


class Spectral3DFFT(nn.Module):
    """True 3D np.fft.irfftn-style spectral grid (zero factor matrices!).
    Uses torch.fft.irfftn with compact low-freq block.
    """
    def __init__(self, grid_res, kx, ky, kz, x_sym=True, color_mode="rank1", v1=None, v2=None):
        super().__init__()
        self.grid_res = grid_res
        self.kx, self.ky, self.kz = kx, ky, kz
        self.x_sym = x_sym
        self.color_mode = color_mode
        self.n_ch = 2 if color_mode == "rank1" else (3 if color_mode == "rank2" else 4)
        # In rfftn along last axis (z), keep kz freqs (0..kz-1)
        # Along x,y keep signed freqs -kx+1..kx-1 (if x_sym, mirror x => only kx freqs)
        # For simplicity, count exact real DOF:
        # With x_sym, we reflect after irfftn or just take kx real-even? Using rfftn on (nx, ny, nz):
        # We store complex coeffs for (2*kx-1, 2*ky-1, kz) using compact indices
        fx = list(range(kx)) + list(range(-kx + 1, 0)) if kx > 1 else [0]
        fy = list(range(ky)) + list(range(-ky + 1, 0)) if ky > 1 else [0]
        fz = list(range(kz))
        ix, iy, iz = np.meshgrid(fx, fy, fz, indexing="ij")
        r2 = (ix / max(kx - 1e-6, 1)) ** 2 + (iy / max(ky - 1e-6, 1)) ** 2 + (iz / max(kz - 1e-6, 1)) ** 2
        mask = r2 <= 1.0
        # For z==0 plane, enforce Hermitian symmetry by keeping only unique half
        self.register_buffer("ix", torch.tensor(ix[mask], dtype=torch.long))
        self.register_buffer("iy", torch.tensor(iy[mask], dtype=torch.long))
        self.register_buffer("iz", torch.tensor(iz[mask], dtype=torch.long))
        self.n_complex = int(mask.sum())
        # Approx real DOFs (factor of ~2 except z=0 conj pairs)
        self.re = nn.Parameter(torch.zeros(self.n_ch, self.n_complex))
        self.im = nn.Parameter(torch.zeros(self.n_ch, self.n_complex))
        with torch.no_grad():
            self.re[0, 0] = -1.0
        if v1 is not None:
            self.register_buffer("v1", torch.tensor(v1))
        if v2 is not None:
            self.register_buffer("v2", torch.tensor(v2))

    def n_params(self):
        return self.n_ch * self.n_complex * 2

    def build_grid(self):
        nx, ny, nz = self.grid_res
        spec = torch.zeros(self.n_ch, nx, ny, nz // 2 + 1, dtype=torch.complex64, device=self.re.device)
        vals = torch.complex(self.re, self.im)
        spec[:, self.ix % nx, self.iy % ny, self.iz] = vals
        g = torch.fft.irfftn(spec, s=(nx, ny, nz), dim=(-3, -2, -1)) * (nx * ny * nz)
        if self.x_sym:
            # take half grid
            return g[:, : nx // 2 + 1, :, :]
        return g

    def forward(self, coords):
        g = self.build_grid()
        raw = trilinear_sample(g, coords, x_sym=self.x_sym)
        sigma = F.softplus(raw[..., 0])
        if self.color_mode == "rank1":
            lum = torch.sigmoid(raw[..., 1])
            rgb = torch.clamp(lum[..., None] * self.v1, 0.0, 1.0)
        elif self.color_mode == "rank2":
            lum = torch.sigmoid(raw[..., 1])
            chr_ = torch.tanh(raw[..., 2]) * 0.5
            rgb = torch.clamp(lum[..., None] * self.v1 + chr_[..., None] * self.v2, 0.0, 1.0)
        else:
            rgb = torch.sigmoid(raw[..., 1:4])
        return sigma, rgb


class TensoRFCP(nn.Module):
    """Low-rank CP decomposition with optional X-symmetry and shared/separate factors."""
    def __init__(self, rx, ry, rz, rank_s, rank_c, x_sym=True, color_mode="rank1",
                 shared=False, v1=None, v2=None, dct_k=None):
        super().__init__()
        self.x_sym = x_sym
        self.color_mode = color_mode
        self.shared = shared
        self.n_c_out = 1 if color_mode == "rank1" else (2 if color_mode == "rank2" else 3)
        self.dct_k = dct_k

        if dct_k is not None:
            kx, ky, kz = dct_k
            self.register_buffer("Mx", build_dct_mat(rx, kx, symmetric_half=x_sym))
            self.register_buffer("My", build_dct_mat(ry, ky, symmetric_half=False))
            self.register_buffer("Mz", build_dct_mat(rz, kz, symmetric_half=False))
            fx, fy, fz = kx, ky, kz
        else:
            fx, fy, fz = rx, ry, rz

        if shared:
            R = rank_s
            self.ux = nn.Parameter(torch.randn(R, fx) * 0.3)
            self.uy = nn.Parameter(torch.randn(R, fy) * 0.3)
            self.uz = nn.Parameter(torch.randn(R, fz) * 0.3)
            self.head = nn.Parameter(torch.randn(1 + self.n_c_out, R) * 0.3)
            self.bias = nn.Parameter(torch.zeros(1 + self.n_c_out))
            with torch.no_grad():
                self.bias[0] = -1.5
        else:
            self.s_ux = nn.Parameter(torch.randn(rank_s, fx) * 0.3)
            self.s_uy = nn.Parameter(torch.randn(rank_s, fy) * 0.3)
            self.s_uz = nn.Parameter(torch.randn(rank_s, fz) * 0.3)
            self.c_ux = nn.Parameter(torch.randn(rank_c, fx) * 0.3)
            self.c_uy = nn.Parameter(torch.randn(rank_c, fy) * 0.3)
            self.c_uz = nn.Parameter(torch.randn(rank_c, fz) * 0.3)
            self.c_head = nn.Parameter(torch.randn(self.n_c_out, rank_c) * 0.3)
            self.s_bias = nn.Parameter(torch.tensor(-1.5))
            self.c_bias = nn.Parameter(torch.zeros(self.n_c_out))

        if v1 is not None:
            self.register_buffer("v1", torch.tensor(v1))
        if v2 is not None:
            self.register_buffer("v2", torch.tensor(v2))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def _eval_1d(self, u, c):
        # u: (R, L), c: (...) in [-1, 1]
        if self.dct_k is not None:
            # skip; caller multiplies by M first
            pass
        L = u.shape[1]
        t = (c * 0.5 + 0.5).clamp(0.0, 1.0) * (L - 1)
        i0 = t.long().clamp(0, L - 2)
        f = t - i0.float()
        # gather: u[:, i0] -> (R, ...)
        v0 = u[:, i0]
        v1 = u[:, i0 + 1]
        return v0 * (1.0 - f) + v1 * f

    def forward(self, coords):
        cx = 2.0 * coords[..., 0].abs() - 1.0 if self.x_sym else coords[..., 0]
        cy, cz = coords[..., 1], coords[..., 2]
        if self.shared:
            ux = self.ux @ self.Mx.T if self.dct_k else self.ux
            uy = self.uy @ self.My.T if self.dct_k else self.uy
            uz = self.uz @ self.Mz.T if self.dct_k else self.uz
            prod = self._eval_1d(ux, cx) * self._eval_1d(uy, cy) * self._eval_1d(uz, cz)  # (R, ...)
            raw = torch.einsum("cr,r...->...c", self.head, prod) + self.bias
        else:
            sux = self.s_ux @ self.Mx.T if self.dct_k else self.s_ux
            suy = self.s_uy @ self.My.T if self.dct_k else self.s_uy
            suz = self.s_uz @ self.Mz.T if self.dct_k else self.s_uz
            cux = self.c_ux @ self.Mx.T if self.dct_k else self.c_ux
            cuy = self.c_uy @ self.My.T if self.dct_k else self.c_uy
            cuz = self.c_uz @ self.Mz.T if self.dct_k else self.c_uz
            sp = (self._eval_1d(sux, cx) * self._eval_1d(suy, cy) * self._eval_1d(suz, cz)).sum(0) + self.s_bias
            cp = self._eval_1d(cux, cx) * self._eval_1d(cuy, cy) * self._eval_1d(cuz, cz)
            cr = torch.einsum("cr,r...->...c", self.c_head, cp) + self.c_bias
            raw = torch.cat([sp[..., None], cr], dim=-1)

        sigma = F.softplus(raw[..., 0])
        if self.color_mode == "rank1":
            lum = torch.sigmoid(raw[..., 1])
            rgb = torch.clamp(lum[..., None] * self.v1, 0.0, 1.0)
        elif self.color_mode == "rank2":
            lum = torch.sigmoid(raw[..., 1])
            chr_ = torch.tanh(raw[..., 2]) * 0.5
            rgb = torch.clamp(lum[..., None] * self.v1 + chr_[..., None] * self.v2, 0.0, 1.0)
        else:
            rgb = torch.sigmoid(raw[..., 1:4])
        return sigma, rgb


class Triplane(nn.Module):
    """Tiny XY+XZ+YZ triplane with X-symmetry, spectral compression optional, mul or sum decoder."""
    def __init__(self, rx, ry, rz, C, x_sym=True, mode="mul", color_mode="rank1",
                 v1=None, v2=None, dct_k=None, use_mlp=False):
        super().__init__()
        self.x_sym = x_sym
        self.mode = mode
        self.color_mode = color_mode
        self.use_mlp = use_mlp
        self.n_c_out = 1 if color_mode == "rank1" else (2 if color_mode == "rank2" else 3)
        self.dct_k = dct_k
        if dct_k is not None:
            kx, ky, kz = dct_k
            self.register_buffer("Mx", build_dct_mat(rx, kx, symmetric_half=x_sym))
            self.register_buffer("My", build_dct_mat(ry, ky, symmetric_half=False))
            self.register_buffer("Mz", build_dct_mat(rz, kz, symmetric_half=False))
            self.pxy = nn.Parameter(torch.randn(C, kx, ky) * 0.3)
            self.pxz = nn.Parameter(torch.randn(C, kx, kz) * 0.3)
            self.pyz = nn.Parameter(torch.randn(C, ky, kz) * 0.3)
        else:
            self.pxy = nn.Parameter(torch.randn(C, rx, ry) * 0.3)
            self.pxz = nn.Parameter(torch.randn(C, rx, rz) * 0.3)
            self.pyz = nn.Parameter(torch.randn(C, ry, rz) * 0.3)

        if use_mlp:
            self.w1 = nn.Parameter(torch.randn(C, 8) * 0.3)
            self.b1 = nn.Parameter(torch.zeros(8))
            self.w2 = nn.Parameter(torch.randn(8, 1 + self.n_c_out) * 0.3)
            self.b2 = nn.Parameter(torch.zeros(1 + self.n_c_out))
            with torch.no_grad():
                self.b2[0] = -1.5
        else:
            self.head = nn.Parameter(torch.randn(C, 1 + self.n_c_out) * 0.3)
            self.bias = nn.Parameter(torch.zeros(1 + self.n_c_out))
            with torch.no_grad():
                self.bias[0] = -1.5

        if v1 is not None:
            self.register_buffer("v1", torch.tensor(v1))
        if v2 is not None:
            self.register_buffer("v2", torch.tensor(v2))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def _sample2d(self, p, u, v):
        # p: (C, Hu, Wv), u, v: (N, S) in [-1, 1]
        C, H, W = p.shape
        orig = u.shape
        tu = (u.reshape(-1) * 0.5 + 0.5).clamp(0.0, 1.0) * (H - 1)
        tv = (v.reshape(-1) * 0.5 + 0.5).clamp(0.0, 1.0) * (W - 1)
        iu = tu.long().clamp(0, H - 2)
        iv = tv.long().clamp(0, W - 2)
        fu = (tu - iu.float())[:, None]
        fv = (tv - iv.float())[:, None]
        pf = p.permute(1, 2, 0).reshape(-1, C)
        base = iu * W + iv
        c00 = pf[base]
        c01 = pf[base + 1]
        c10 = pf[base + W]
        c11 = pf[base + W + 1]
        c0 = c00 + (c01 - c00) * fv
        c1 = c10 + (c11 - c10) * fv
        return (c0 + (c1 - c0) * fu).reshape(*orig, C)

    def forward(self, coords):
        cx = 2.0 * coords[..., 0].abs() - 1.0 if self.x_sym else coords[..., 0]
        cy, cz = coords[..., 1], coords[..., 2]
        if self.dct_k is not None:
            pxy = torch.einsum("cij,xi,yj->cxy", self.pxy, self.Mx, self.My)
            pxz = torch.einsum("cik,xi,zk->cxz", self.pxz, self.Mx, self.Mz)
            pyz = torch.einsum("cjk,yj,zk->cyz", self.pyz, self.My, self.Mz)
        else:
            pxy, pxz, pyz = self.pxy, self.pxz, self.pyz
        fxy = self._sample2d(pxy, cx, cy)
        fxz = self._sample2d(pxz, cx, cz)
        fyz = self._sample2d(pyz, cy, cz)
        if self.mode == "mul":
            f = fxy * fxz * fyz
        else:
            f = fxy + fxz + fyz
        if self.use_mlp:
            h = F.relu(f @ self.w1 + self.b1)
            raw = h @ self.w2 + self.b2
        else:
            raw = f @ self.head + self.bias
        sigma = F.softplus(raw[..., 0])
        if self.color_mode == "rank1":
            lum = torch.sigmoid(raw[..., 1])
            rgb = torch.clamp(lum[..., None] * self.v1, 0.0, 1.0)
        elif self.color_mode == "rank2":
            lum = torch.sigmoid(raw[..., 1])
            chr_ = torch.tanh(raw[..., 2]) * 0.5
            rgb = torch.clamp(lum[..., None] * self.v1 + chr_[..., None] * self.v2, 0.0, 1.0)
        else:
            rgb = torch.sigmoid(raw[..., 1:4])
        return sigma, rgb


def train_and_eval(name, model, data, steps=1800, batch=4096, n_samples=40, lr=0.02, tv_w=0.0):
    t0 = time.time()
    device = data["device"]
    model = model.to(device)
    bmin = torch.tensor(BBOX_MIN, device=device)
    bmax = torch.tensor(BBOX_MAX, device=device)

    ro_tr, rd_tr = precompute_rays_np(data["train_poses"].cpu().numpy(), data["focal"])
    ro_va, rd_va = precompute_rays_np(data["val_poses"].cpu().numpy(), data["focal"])
    ro_tr = torch.from_numpy(ro_tr.reshape(-1, 3)).to(device)
    rd_tr = torch.from_numpy(rd_tr.reshape(-1, 3)).to(device)
    gt_tr = data["train_imgs"].reshape(-1, 3)

    ro_va = torch.from_numpy(ro_va).to(device)
    rd_va = torch.from_numpy(rd_va).to(device)
    gt_va_np = data["val_imgs"].cpu().numpy()

    n_rays = ro_tr.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for step in range(steps):
        idx = torch.randint(0, n_rays, (batch,), device=device)
        ro, rd, gt = ro_tr[idx], rd_tr[idx], gt_tr[idx]
        pts, dts, hit = sample_points_aabb(ro, rd, n_samples, bmin, bmax, rand=True)
        coords = norm_coords(pts, bmin, bmax)
        sigma, rgb = model(coords)
        pred = volume_render(sigma, rgb, dts, hit)
        loss = F.mse_loss(pred, gt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for v in range(ro_va.shape[0]):
            ro = ro_va[v].reshape(-1, 3)
            rd = rd_va[v].reshape(-1, 3)
            pts, dts, hit = sample_points_aabb(ro, rd, n_samples, bmin, bmax, rand=False)
            coords = norm_coords(pts, bmin, bmax)
            sigma, rgb = model(coords)
            pred = volume_render(sigma, rgb, dts, hit).reshape(100, 100, 3)
            preds.append(pred.cpu().numpy())
    preds = np.stack(preds, 0)
    pm, pmin, pmax, _ = compute_psnr_batch(preds, gt_va_np)
    dt = time.time() - t0
    print(f"{name:<36} params={model.n_params():>5} | val PSNR={pm:5.2f} (min {pmin:5.2f}, max {pmax:5.2f}) | {dt:4.1f}s")
    return pm, model.n_params()


if __name__ == "__main__":
    data = load_train_val(90)
    v1, v2 = get_color_basis(data["imgs_np"])
    print("v1:", np.round(v1, 4), "v2:", np.round(v2, 4))

    configs = [
        # --- 3D DCT Spectral Grids (X-symmetric) ---
        ("DCT3D sym r1 (6,10,7)", Spectral3DDCT((10, 18, 12), 6, 10, 7, True, "rank1", v1, v2)),
        ("DCT3D sym r1 (8,12,9)", Spectral3DDCT((12, 22, 16), 8, 12, 9, True, "rank1", v1, v2)),
        ("DCT3D sym r1 (10,16,12)", Spectral3DDCT((14, 26, 18), 10, 16, 12, True, "rank1", v1, v2)),
        ("DCT3D sym r2 (8,12,9)", Spectral3DDCT((12, 22, 16), 8, 12, 9, True, "rank2", v1, v2)),
        ("DCT3D sym r3 (8,12,9)", Spectral3DDCT((12, 22, 16), 8, 12, 9, True, "rank3", v1, v2)),
        ("DCT3D FULL r1 (8,12,9)", Spectral3DDCT((16, 22, 16), 8, 12, 9, False, "rank1", v1, v2)),

        # --- TensoRF-CP (X-symmetric) ---
        ("CP sym r1 shared R=12 (10,18,12)", TensoRFCP(10, 18, 12, 12, 0, True, "rank1", True, v1, v2)),
        ("CP sym r1 shared R=24 (12,22,16)", TensoRFCP(12, 22, 16, 24, 0, True, "rank1", True, v1, v2)),
        ("CP sym r1 sep R=16/8 (12,22,16)", TensoRFCP(12, 22, 16, 16, 8, True, "rank1", False, v1, v2)),
        ("CP sym r1 sep R=24/12 (12,22,16)", TensoRFCP(12, 22, 16, 24, 12, True, "rank1", False, v1, v2)),
        ("CP-DCT sym r1 shared R=24 (8,12,9)", TensoRFCP(12, 22, 16, 24, 0, True, "rank1", True, v1, v2, dct_k=(8, 12, 9))),
        ("CP-DCT sym r1 sep R=24/12 (8,12,9)", TensoRFCP(12, 22, 16, 24, 12, True, "rank1", False, v1, v2, dct_k=(8, 12, 9))),

        # --- Triplane (X-symmetric) ---
        ("Tri mul r1 C=2 (10,18,12)", Triplane(10, 18, 12, 2, True, "mul", "rank1", v1, v2)),
        ("Tri mul r1 C=4 (10,18,12)", Triplane(10, 18, 12, 4, True, "mul", "rank1", v1, v2)),
        ("Tri sum+MLP r1 C=2 (10,18,12)", Triplane(10, 18, 12, 2, True, "sum", "rank1", v1, v2, use_mlp=True)),
        ("Tri sum+MLP r1 C=4 (10,18,12)", Triplane(10, 18, 12, 4, True, "sum", "rank1", v1, v2, use_mlp=True)),
        ("Tri-DCT mul r1 C=4 (6,10,7)", Triplane(12, 22, 16, 4, True, "mul", "rank1", v1, v2, dct_k=(6, 10, 7))),
        ("Tri-DCT sum+MLP r1 C=2 (6,10,7)", Triplane(12, 22, 16, 2, True, "sum", "rank1", v1, v2, dct_k=(6, 10, 7), use_mlp=True)),
    ]

    for name, m in configs:
        train_and_eval(name, m, data, steps=1800, batch=4096, n_samples=40, lr=0.025)
