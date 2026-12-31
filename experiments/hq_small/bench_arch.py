import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

BBOX_LO = (-0.75, -1.25, -0.65)
BBOX_HI = (0.75, 1.25, 1.12)
BBOX_CENTER = (0.0, 0.0, 0.235)
BBOX_HALF = (0.75, 1.25, 0.885)
T_NEAR = 2.75
T_FAR = 5.40


def load_data(split_val=True):
    d = np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
    imgs = d["images"].astype(np.float32)  # (100,100,100,3)
    poses = d["poses"].astype(np.float32)  # (100,4,4)
    focal = float(d["focal"])
    yy, xx = np.mgrid[-50:50, -50:50]
    dirs_cam = np.stack([xx / focal, -yy / focal, -np.ones_like(xx)], axis=-1).astype(np.float32)

    all_o, all_d = [], []
    for k in range(len(poses)):
        R = poses[k, :3, :3]
        t = poses[k, :3, 3]
        rays_d = dirs_cam @ R.T
        rays_o = np.broadcast_to(t, rays_d.shape).copy()
        all_o.append(rays_o)
        all_d.append(rays_d)
    all_o = np.stack(all_o, 0)  # (100,100,100,3)
    all_d = np.stack(all_d, 0)  # (100,100,100,3)

    if split_val:
        tr_idx = np.arange(0, 90)
        va_idx = np.arange(90, 100)
    else:
        tr_idx = np.arange(0, 100)
        va_idx = np.arange(90, 100)

    return (
        torch.from_numpy(all_o[tr_idx].reshape(-1, 3)),
        torch.from_numpy(all_d[tr_idx].reshape(-1, 3)),
        torch.from_numpy(imgs[tr_idx].reshape(-1, 3)),
        torch.from_numpy(all_o[va_idx]),
        torch.from_numpy(all_d[va_idx]),
        torch.from_numpy(imgs[va_idx]),
        torch.from_numpy(poses[va_idx, :3, 3]),
        focal,
    )


def volume_render(sigma_raw, rgb_logits, dt, d_norm=None, dens_mode="relu", use_dt_norm=False):
    # sigma_raw: (..., N), rgb_logits: (..., N, 3)
    if dens_mode == "relu":
        sigma = F.relu(sigma_raw)
    elif dens_mode == "relu2":
        sigma = F.relu(sigma_raw) ** 2
    elif dens_mode == "softplus":
        sigma = F.softplus(sigma_raw)
    elif dens_mode == "exp":
        sigma = torch.exp(torch.clamp(sigma_raw, -10.0, 5.0))
    else:
        raise ValueError(dens_mode)

    if use_dt_norm and d_norm is not None:
        s = sigma * (dt * d_norm)
    else:
        s = sigma * dt

    # exact NeRF weights: w_i = T_i * (1 - exp(-s_i)), black background
    alpha = 1.0 - torch.exp(-s)
    cum = torch.cumsum(s, dim=-1)
    # T_i = exp(-sum_{j<i} s_j)
    T = torch.exp(-torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], dim=-1))
    w = T * alpha
    rgb = torch.sigmoid(rgb_logits)
    out = (w.unsqueeze(-1) * rgb).sum(dim=-2)
    return out


class BaseNeRF(nn.Module):
    def __init__(self, arch, H=36, L=8, use_view=True, use_abs_x=False, dens_mode="relu",
                 omega_in=6.0, omega_h=1.0, use_bbox_norm=True, use_pe=0, use_sun=False,
                 view_hidden=0, skip_mode="g"):
        super().__init__()
        self.arch = arch
        self.H = H
        self.L = L
        self.use_view = use_view
        self.use_abs_x = use_abs_x
        self.dens_mode = dens_mode
        self.omega_in = omega_in
        self.omega_h = omega_h
        self.use_bbox_norm = use_bbox_norm
        self.use_pe = use_pe
        self.use_sun = use_sun
        self.view_hidden = view_hidden
        self.skip_mode = skip_mode

        self.register_buffer("center", torch.tensor(BBOX_CENTER, dtype=torch.float32))
        self.register_buffer("bhalf", torch.tensor(BBOX_HALF, dtype=torch.float32))

        in_dim = 3 + 6 * use_pe
        if arch in ("wt_siren", "wt_finer", "wt_mfn", "wt_res_siren"):
            self.W_in = nn.Parameter(torch.empty(in_dim, H))
            self.b_in = nn.Parameter(torch.zeros(H))
            self.W_h = nn.Parameter(torch.empty(H, H))
            self.b_h = nn.Parameter(torch.zeros(H))
            nn.init.uniform_(self.W_in, -1.0 / in_dim, 1.0 / in_dim)
            nn.init.uniform_(self.W_h, -math.sqrt(6.0 / H) / max(omega_h, 1.0), math.sqrt(6.0 / H) / max(omega_h, 1.0))
        elif arch == "wt_siren_bias":
            self.W_in = nn.Parameter(torch.empty(in_dim, H))
            self.b_in = nn.Parameter(torch.zeros(H))
            self.W_h = nn.Parameter(torch.empty(H, H))
            self.b_h = nn.Parameter(torch.zeros(L, H))
            nn.init.uniform_(self.W_in, -1.0 / in_dim, 1.0 / in_dim)
            nn.init.uniform_(self.W_h, -math.sqrt(6.0 / H), math.sqrt(6.0 / H))
        elif arch == "wt_siren_film":
            self.W_in = nn.Parameter(torch.empty(in_dim, H))
            self.b_in = nn.Parameter(torch.zeros(H))
            self.W_h = nn.Parameter(torch.empty(H, H))
            self.b_h = nn.Parameter(torch.zeros(L, H))
            self.s_h = nn.Parameter(torch.ones(L, H))
            nn.init.uniform_(self.W_in, -1.0 / in_dim, 1.0 / in_dim)
            nn.init.uniform_(self.W_h, -math.sqrt(6.0 / H), math.sqrt(6.0 / H))
        elif arch == "wt2_siren":
            self.W_in = nn.Parameter(torch.empty(in_dim, H))
            self.b_in = nn.Parameter(torch.zeros(H))
            self.W_h0 = nn.Parameter(torch.empty(H, H))
            self.b_h0 = nn.Parameter(torch.zeros(H))
            self.W_h1 = nn.Parameter(torch.empty(H, H))
            self.b_h1 = nn.Parameter(torch.zeros(H))
            nn.init.uniform_(self.W_in, -1.0 / in_dim, 1.0 / in_dim)
            nn.init.uniform_(self.W_h0, -math.sqrt(6.0 / H), math.sqrt(6.0 / H))
            nn.init.uniform_(self.W_h1, -math.sqrt(6.0 / H), math.sqrt(6.0 / H))
        elif arch in ("untied_siren", "untied_silu", "untied_finer"):
            self.W_in = nn.Parameter(torch.empty(in_dim, H))
            self.b_in = nn.Parameter(torch.zeros(H))
            self.Ws = nn.ParameterList([nn.Parameter(torch.empty(H, H)) for _ in range(L - 1)])
            self.bs = nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(L - 1)])
            if arch == "untied_silu":
                nn.init.kaiming_uniform_(self.W_in, a=0.0)
                for W in self.Ws:
                    nn.init.kaiming_uniform_(W, a=0.0)
            else:
                nn.init.uniform_(self.W_in, -1.0 / in_dim, 1.0 / in_dim)
                for W in self.Ws:
                    nn.init.uniform_(W, -math.sqrt(6.0 / H), math.sqrt(6.0 / H))
        elif arch == "wt_rff_siren":
            # 0-byte deterministic Fourier features (K=16 freqs -> 32 dims)
            K = 16
            B = torch.sin(torch.arange(1, 3 * K + 1, dtype=torch.float32).reshape(3, K) ** 2) * 3.0
            # also include raw 3D coords -> 3 + 2*K? Or just sin/cos -> 2*K
            self.register_buffer("B_rff", B)
            in_d = 3 + 2 * K
            self.W_in = nn.Parameter(torch.empty(in_d, H))
            self.b_in = nn.Parameter(torch.zeros(H))
            self.W_h = nn.Parameter(torch.empty(H, H))
            self.b_h = nn.Parameter(torch.zeros(H))
            nn.init.uniform_(self.W_in, -1.0 / in_d, 1.0 / in_d)
            nn.init.uniform_(self.W_h, -math.sqrt(6.0 / H), math.sqrt(6.0 / H))
        else:
            raise ValueError(f"Unknown arch: {arch}")

        # Output head
        if use_view and view_hidden > 0:
            self.W_sig = nn.Parameter(torch.empty(H, 1))
            self.b_sig = nn.Parameter(torch.zeros(1))
            self.W_v1 = nn.Parameter(torch.empty(H + 3, view_hidden))
            self.b_v1 = nn.Parameter(torch.zeros(view_hidden))
            self.W_v2 = nn.Parameter(torch.empty(view_hidden, 3))
            self.b_v2 = nn.Parameter(torch.zeros(3))
            nn.init.uniform_(self.W_sig, -math.sqrt(6.0 / H), math.sqrt(6.0 / H))
            nn.init.uniform_(self.W_v1, -math.sqrt(6.0 / (H + 3)), math.sqrt(6.0 / (H + 3)))
            nn.init.uniform_(self.W_v2, -math.sqrt(6.0 / view_hidden), math.sqrt(6.0 / view_hidden))
        else:
            self.W_out = nn.Parameter(torch.empty(H, 4))
            self.b_out = nn.Parameter(torch.zeros(4))
            nn.init.uniform_(self.W_out, -math.sqrt(6.0 / H), math.sqrt(6.0 / H))
            if use_view:
                self.W_d = nn.Parameter(torch.zeros(3, 3))

        if dens_mode == "exp":
            with torch.no_grad():
                if hasattr(self, "b_sig"):
                    self.b_sig.fill_(-2.0)
                else:
                    self.b_out[0] = -2.0
        elif dens_mode == "relu2":
            with torch.no_grad():
                if hasattr(self, "b_sig"):
                    self.b_sig.fill_(0.0)
                else:
                    self.b_out[0] = 0.0

        if use_sun:
            self.sun = nn.Parameter(torch.tensor([0.05, -0.04, 0.09], dtype=torch.float32))

    def encode_x(self, X):
        if self.use_bbox_norm:
            x = (X - self.center) / self.bhalf
        else:
            x = X
        if self.use_abs_x:
            x = torch.cat([x[..., :1].abs(), x[..., 1:]], dim=-1)
        if self.arch == "wt_rff_siren":
            proj = x @ self.B_rff
            return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)
        if self.use_pe > 0:
            feats = [x]
            for k in range(self.use_pe):
                freq = (2.0 ** k) * math.pi
                feats.append(torch.sin(x * freq))
                feats.append(torch.cos(x * freq))
            return torch.cat(feats, dim=-1)
        return x

    def forward(self, X, d_unit):
        x = self.encode_x(X)
        H = self.H
        if self.arch == "wt_siren" or self.arch == "wt_rff_siren":
            g = torch.sin(x @ self.W_in * self.omega_in + self.b_in)
            h = g
            for _ in range(self.L):
                z = h @ self.W_h * self.omega_h + self.b_h
                if self.skip_mode == "g":
                    h = torch.sin(z + g)
                elif self.skip_mode == "res":
                    h = h + torch.sin(z)
                else:
                    h = torch.sin(z)
        elif self.arch == "wt_res_siren":
            g = torch.sin(x @ self.W_in * self.omega_in + self.b_in)
            h = g
            for _ in range(self.L):
                h = h + 0.5 * torch.sin(h @ self.W_h * self.omega_h + self.b_h + g)
        elif self.arch == "wt_finer":
            z0 = x @ self.W_in * self.omega_in + self.b_in
            g = torch.sin((z0.abs() + 1.0) * z0)
            h = g
            for _ in range(self.L):
                z = h @ self.W_h * self.omega_h + self.b_h + g
                h = torch.sin((z.abs() + 1.0) * z)
        elif self.arch == "wt_mfn":
            g = torch.sin(x @ self.W_in * self.omega_in + self.b_in)
            h = g
            for _ in range(self.L):
                z = h @ self.W_h * self.omega_h + self.b_h
                h = torch.sin(z) * g
        elif self.arch == "wt_siren_bias":
            g = torch.sin(x @ self.W_in * self.omega_in + self.b_in)
            h = g
            for k in range(self.L):
                h = torch.sin(h @ self.W_h * self.omega_h + self.b_h[k] + g)
        elif self.arch == "wt_siren_film":
            g = torch.sin(x @ self.W_in * self.omega_in + self.b_in)
            h = g
            for k in range(self.L):
                h = torch.sin((h @ self.W_h * self.omega_h) * self.s_h[k] + self.b_h[k] + g)
        elif self.arch == "wt2_siren":
            g = torch.sin(x @ self.W_in * self.omega_in + self.b_in)
            h = g
            for k in range(self.L):
                if k % 2 == 0:
                    h = torch.sin(h @ self.W_h0 * self.omega_h + self.b_h0 + g)
                else:
                    h = torch.sin(h @ self.W_h1 * self.omega_h + self.b_h1 + g)
        elif self.arch == "untied_siren":
            h = g = torch.sin(x @ self.W_in * self.omega_in + self.b_in)
            for k, (W, b) in enumerate(zip(self.Ws, self.bs)):
                h = torch.sin(h @ W * self.omega_h + b)
        elif self.arch == "untied_finer":
            z0 = x @ self.W_in * self.omega_in + self.b_in
            h = torch.sin((z0.abs() + 1.0) * z0)
            for W, b in zip(self.Ws, self.bs):
                z = h @ W * self.omega_h + b
                h = torch.sin((z.abs() + 1.0) * z)
        elif self.arch == "untied_silu":
            h = F.silu(x @ self.W_in + self.b_in)
            for W, b in zip(self.Ws, self.bs):
                h = F.silu(h @ W + b)

        if self.use_view and self.view_hidden > 0:
            sigma = (h @ self.W_sig + self.b_sig).squeeze(-1)
            d_exp = d_unit.unsqueeze(-2).expand(*h.shape[:-1], 3)
            vh = F.silu(torch.cat([h, d_exp], dim=-1) @ self.W_v1 + self.b_v1)
            rgb = vh @ self.W_v2 + self.b_v2
        else:
            out = h @ self.W_out + self.b_out
            sigma = out[..., 0]
            rgb = out[..., 1:]
            if self.use_view and d_unit is not None:
                d_term = d_unit @ self.W_d
                if d_term.ndim == rgb.ndim - 1:
                    d_term = d_term.unsqueeze(-2)
                rgb = rgb + d_term
        return sigma, rgb

    def nparams(self):
        return sum(p.numel() for p in self.parameters())


def eval_model(model, va_o, va_d, va_im, va_cam, N=64, use_bbox_mask=True, use_dt_norm=False):
    model.eval()
    ts = torch.linspace(T_NEAR, T_FAR, N, device=DEVICE)
    dt = (T_FAR - T_NEAR) / (N - 1)
    lo = torch.tensor(BBOX_LO, device=DEVICE)
    hi = torch.tensor(BBOX_HI, device=DEVICE)
    psnrs = []
    with torch.no_grad():
        for k in range(len(va_im)):
            ro = va_o[k].to(DEVICE)   # (100,100,3)
            rd = va_d[k].to(DEVICE)   # (100,100,3)
            gt = va_im[k].to(DEVICE)  # (100,100,3)
            d_norm = rd.norm(dim=-1, keepdim=True)
            d_unit = rd / d_norm
            # (10000, N, 3)
            ro_f = ro.reshape(-1, 3)
            rd_f = rd.reshape(-1, 3)
            du_f = d_unit.reshape(-1, 3)
            dn_f = d_norm.reshape(-1, 1)

            X = ro_f.unsqueeze(1) + rd_f.unsqueeze(1) * ts.view(1, N, 1)
            if use_bbox_mask:
                m = ((X >= lo) & (X <= hi)).all(dim=-1)
                sigma = torch.full((10000, N), -1e4, device=DEVICE)
                rgb = torch.zeros((10000, N, 3), device=DEVICE)
                if m.any():
                    xm = X[m]
                    if model.use_view and model.view_hidden > 0:
                        dm = du_f.unsqueeze(1).expand(10000, N, 3)[m]
                        sm, cm = model(xm.unsqueeze(1), dm)
                        sigma[m] = sm.squeeze(1)
                        rgb[m] = cm.squeeze(1)
                    else:
                        sm, cm = model(xm, None)
                        sigma[m] = sm
                        if model.use_view:
                            dm = du_f.unsqueeze(1).expand(10000, N, 3)[m]
                            cm = cm + dm @ model.W_d
                        rgb[m] = cm
            else:
                sigma, rgb = model(X, du_f)
            pred = volume_render(sigma, rgb, dt, dn_f, model.dens_mode, use_dt_norm)
            if model.use_sun:
                cam = va_cam[k].to(DEVICE)
                pred = pred * (1.0 + (cam * model.sun).sum())
            pred = pred.reshape(100, 100, 3).clamp(0.0, 1.0)
            mse = ((pred - gt) ** 2).mean().item()
            psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def run_exp(name, tr_o, tr_d, tr_im, va_o, va_d, va_im, va_cam, steps=3500, batch=4096, N=64,
            lr=4e-3, wd=0.0, use_bbox_mask=True, use_dt_norm=False, **model_kw):
    torch.manual_seed(42)
    model = BaseNeRF(**model_kw).to(DEVICE)
    # quick patch for masked view_hidden forward: evaluate unmasked or pass exact d
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.03)

    tr_o_d = tr_o.to(DEVICE)
    tr_d_d = tr_d.to(DEVICE)
    tr_im_d = tr_im.to(DEVICE)
    tr_dn_d = tr_d_d.norm(dim=-1, keepdim=True)
    tr_du_d = tr_d_d / tr_dn_d
    n_rays = tr_o_d.shape[0]
    lo = torch.tensor(BBOX_LO, device=DEVICE)
    hi = torch.tensor(BBOX_HI, device=DEVICE)
    dt = (T_FAR - T_NEAR) / N

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_rays, (batch,), device=DEVICE)
        ro = tr_o_d[idx]
        rd = tr_d_d[idx]
        du = tr_du_d[idx]
        dn = tr_dn_d[idx]
        gt = tr_im_d[idx]

        # stratified random jitter
        edges = torch.linspace(0.0, 1.0, N + 1, device=DEVICE)[:-1]
        ts = T_NEAR + (edges + torch.rand(batch, N, device=DEVICE) / N) * (T_FAR - T_NEAR)
        X = ro.unsqueeze(1) + rd.unsqueeze(1) * ts.unsqueeze(-1)

        if use_bbox_mask:
            m = ((X >= lo) & (X <= hi)).all(dim=-1)
            sigma = torch.full((batch, N), -1e4, device=DEVICE)
            rgb = torch.zeros((batch, N, 3), device=DEVICE)
            if m.any():
                # flatten masked points cleanly
                xm = X[m]
                if model.use_view and model.view_hidden > 0:
                    dm = du.unsqueeze(1).expand(batch, N, 3)[m]
                    sm, cm = model(xm.unsqueeze(1), dm)
                    sigma[m] = sm.squeeze(1)
                    rgb[m] = cm.squeeze(1)
                else:
                    sm, cm = model(xm, None)
                    sigma[m] = sm
                    if model.use_view:
                        # add d contribution directly
                        dm = du.unsqueeze(1).expand(batch, N, 3)[m]
                        cm = cm + dm @ model.W_d
                    rgb[m] = cm
        else:
            sigma, rgb = model(X, du)

        pred = volume_render(sigma, rgb, dt, dn, model.dens_mode, use_dt_norm)
        if model.use_sun:
            pred = pred * (1.0 + (ro * model.sun).sum(dim=-1, keepdim=True))
        loss = F.mse_loss(pred, gt)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    dt_s = time.perf_counter() - t0
    # Eval cleanly (use_bbox_mask=False avoids view shape quirk if any)
    vm, vmin, vmax = eval_model(model, va_o, va_d, va_im, va_cam, N=N, use_bbox_mask=use_bbox_mask, use_dt_norm=use_dt_norm)
    print(f"{name:<32} params={model.nparams():>5} | val={vm:5.2f} dB ({vmin:5.2f}..{vmax:5.2f}) | {dt_s:4.1f}s")
    return vm, model.nparams(), dt_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--suite", type=str, default="core")
    args = ap.parse_args()

    data = load_data(split_val=True)
    tr_o, tr_d, tr_im, va_o, va_d, va_im, va_cam, focal = data
    print(f"Device={DEVICE} steps={args.steps} batch={args.batch} suite={args.suite}")

    if args.suite == "core":
        configs = [
            # ~1800-2100 params (~2KB base-95 1B/p)
            ("wt_siren_H38_L8_v_relu",   dict(arch="wt_siren", H=38, L=8, use_view=True, dens_mode="relu", omega_in=8.0)),
            ("wt_siren_H38_L8_absx",     dict(arch="wt_siren", H=38, L=8, use_view=True, use_abs_x=True, dens_mode="relu", omega_in=8.0)),
            ("wt_siren_H38_L8_v_exp",    dict(arch="wt_siren", H=38, L=8, use_view=True, dens_mode="exp", omega_in=8.0)),
            ("wt_siren_H38_L8_v_relu2",  dict(arch="wt_siren", H=38, L=8, use_view=True, dens_mode="relu2", omega_in=8.0)),
            ("wt_siren_H38_L8_v_sp",     dict(arch="wt_siren", H=38, L=8, use_view=True, dens_mode="softplus", omega_in=8.0)),
            ("wt_siren_H38_L8_nov_sun",  dict(arch="wt_siren", H=38, L=8, use_view=False, use_sun=True, dens_mode="relu", omega_in=8.0)),
            ("wt_siren_H38_L8_v_sun",    dict(arch="wt_siren", H=38, L=8, use_view=True, use_sun=True, dens_mode="relu", omega_in=8.0)),
            ("wt_finer_H38_L8_v_relu",   dict(arch="wt_finer", H=38, L=8, use_view=True, dens_mode="relu", omega_in=4.0)),
            ("wt_mfn_H38_L8_v_relu",     dict(arch="wt_mfn", H=38, L=8, use_view=True, dens_mode="relu", omega_in=8.0)),
            ("wt_res_H38_L8_v_relu",     dict(arch="wt_res_siren", H=38, L=8, use_view=True, dens_mode="relu", omega_in=8.0)),
            ("wt_siren_bias_H36_L8",     dict(arch="wt_siren_bias", H=36, L=8, use_view=True, dens_mode="relu", omega_in=8.0)),
            ("wt_siren_film_H34_L8",     dict(arch="wt_siren_film", H=34, L=8, use_view=True, dens_mode="relu", omega_in=8.0)),
            ("wt2_siren_H26_L8",         dict(arch="wt2_siren", H=26, L=8, use_view=True, dens_mode="relu", omega_in=8.0)),
            ("wt_rff_H32_L8",            dict(arch="wt_rff_siren", H=32, L=8, use_view=True, dens_mode="relu", omega_in=1.0)),
            ("untied_siren_H26_L4",      dict(arch="untied_siren", H=26, L=4, use_view=True, dens_mode="relu", omega_in=8.0)),
            ("untied_pe4_silu_H22_L4",   dict(arch="untied_silu", H=22, L=4, use_pe=4, use_view=True, dens_mode="relu", lr=5e-3)),
            ("untied_pe4_siren_H22_L4",  dict(arch="untied_siren", H=22, L=4, use_pe=4, use_view=True, dens_mode="relu", omega_in=2.0)),
        ]
    elif args.suite == "4k":
        configs = [
            ("wt_siren_H56_L8_v_relu",   dict(arch="wt_siren", H=56, L=8, use_view=True, dens_mode="relu", omega_in=8.0)),
            ("wt_siren_H56_L8_v_exp",    dict(arch="wt_siren", H=56, L=8, use_view=True, dens_mode="exp", omega_in=8.0)),
            ("wt_siren_H56_L8_v_sp",     dict(arch="wt_siren", H=56, L=8, use_view=True, dens_mode="softplus", omega_in=8.0)),
            ("wt_siren_H54_L8_vh12",     dict(arch="wt_siren", H=54, L=8, use_view=True, view_hidden=12, dens_mode="exp", omega_in=8.0)),
            ("wt_siren_bias_H52_L8",     dict(arch="wt_siren_bias", H=52, L=8, use_view=True, dens_mode="exp", omega_in=8.0)),
            ("wt_siren_film_H50_L8",     dict(arch="wt_siren_film", H=50, L=8, use_view=True, dens_mode="exp", omega_in=8.0)),
            ("wt2_siren_H38_L8",         dict(arch="wt2_siren", H=38, L=8, use_view=True, dens_mode="exp", omega_in=8.0)),
            ("wt_rff_H48_L8",            dict(arch="wt_rff_siren", H=48, L=8, use_view=True, dens_mode="exp", omega_in=1.0)),
            ("untied_siren_H34_L4",      dict(arch="untied_siren", H=34, L=4, use_view=True, dens_mode="exp", omega_in=8.0)),
            ("untied_pe4_silu_H32_L4",   dict(arch="untied_silu", H=32, L=4, use_pe=4, use_view=True, dens_mode="exp", lr=4e-3)),
            ("untied_pe5_silu_H30_L4",   dict(arch="untied_silu", H=30, L=4, use_pe=5, use_view=True, dens_mode="exp", lr=4e-3)),
            ("untied_pe4_siren_H32_L4",  dict(arch="untied_siren", H=32, L=4, use_pe=4, use_view=True, dens_mode="exp", omega_in=2.0)),
        ]
    else:
        raise ValueError(args.suite)

    for name, kw in configs:
        run_kw = dict(kw)
        lr = run_kw.pop("lr", 4e-3)
        run_exp(name, tr_o, tr_d, tr_im, va_o, va_d, va_im, va_cam,
                steps=args.steps, batch=args.batch, N=64, lr=lr, **run_kw)


if __name__ == "__main__":
    main()
