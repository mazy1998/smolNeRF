"""Find the Pareto frontier of Weight-Tied Recurrent SIREN pure-NeRF on train_data.npz."""
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(6)

def load_data():
    d = np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    i_g, j_g = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dirs_cam = np.stack([(i_g - 50) / focal, -(j_g - 50) / focal, -np.ones_like(i_g)], -1).astype(np.float32)
    return torch.tensor(imgs), torch.tensor(poses), torch.tensor(dirs_cam), focal

class TiedSIREN(nn.Module):
    def __init__(self, H=12, L=4, mirror=True, use_sun=True, w0=5.0, per_step_scale=False, use_bh=True, signed_x_sun=False):
        super().__init__()
        self.H = H; self.L = L; self.mirror = mirror; self.use_sun = use_sun
        self.per_step_scale = per_step_scale; self.use_bh = use_bh; self.signed_x_sun = signed_x_sun
        self.W0 = nn.Parameter(torch.empty(3, H))
        self.b0 = nn.Parameter(torch.zeros(H))
        nn.init.uniform_(self.W0, -w0 / 3, w0 / 3)
        self.Wh = nn.Parameter(torch.empty(H, H))
        nn.init.uniform_(self.Wh, -math.sqrt(6 / H), math.sqrt(6 / H))
        if use_bh:
            self.bh = nn.Parameter(torch.zeros(H))
        else:
            self.bh = None
        if per_step_scale:
            self.gs = nn.Parameter(torch.ones(L))
        self.Wo = nn.Parameter(torch.empty(H, 4))
        self.bo = nn.Parameter(torch.tensor([0.2, 0.2, 0.0, -0.5]))
        nn.init.uniform_(self.Wo, -math.sqrt(6 / H), math.sqrt(6 / H))
        if use_sun:
            self.S = nn.Parameter(torch.tensor([0.022, -0.027, 0.032]))
        if signed_x_sun:
            self.sx = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        if self.mirror:
            x_in = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        else:
            x_in = x
        h0 = torch.sin(x_in @ self.W0 + self.b0)
        h = h0
        for k in range(self.L):
            z = h @ self.Wh
            if self.bh is not None:
                z = z + self.bh
            if self.per_step_scale:
                z = z * self.gs[k]
            h = torch.sin(z + h0)
        out = h @ self.Wo + self.bo
        sr, cr = out[..., 0], out[..., 1:]
        if self.signed_x_sun:
            cr = cr + x[..., :1] * self.sx
        return sr, cr

def render(model, ro, rd, t_base, t_j, soft_beta=0.0):
    # ro: (..., 3), rd: (..., 3), t_j: (..., N)
    dt = (t_base[-1] - t_base[0]) / max(1, len(t_base) - 1)
    x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_j.unsqueeze(-1)
    sr, cr = model(x)
    if soft_beta > 0:
        s = F.softplus(sr, beta=soft_beta) * dt
    else:
        s = F.relu(sr) * dt
    c = torch.sigmoid(cr)
    T_end = torch.exp(-torch.cumsum(s, dim=-1))
    T_prev = torch.cat([torch.ones_like(T_end[..., :1]), T_end[..., :-1]], dim=-1)
    rgb = ((T_prev - T_end).unsqueeze(-1) * c).sum(dim=-2)
    if model.use_sun:
        gain = 1.0 + (ro * model.S).sum(dim=-1, keepdim=True)
        rgb = rgb * F.relu(gain)
    return rgb

@torch.no_grad()
def eval_views(model, imgs_t, poses_t, dirs_cam_t, idxs, n_samples=32):
    t_vals = torch.linspace(2.84, 5.33, n_samples)
    psnrs = []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        o = p[:3, 3].expand(100, 100, 3)
        rgb = render(model, o, rd, t_vals, t_vals.expand(100, 100, n_samples), soft_beta=0.0)
        mse = F.mse_loss(torch.clamp(rgb, 0.0, 1.0), imgs_t[k]).item()
        psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))

def build_rays(imgs_t, poses_t, dirs_cam_t, idxs):
    os_l, ds_l, cs_l = [], [], []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        os_l.append(p[:3, 3].expand(100, 100, 3).reshape(-1, 3))
        ds_l.append(rd.reshape(-1, 3))
        cs_l.append(imgs_t[k].reshape(-1, 3))
    return torch.cat(os_l), torch.cat(ds_l), torch.cat(cs_l)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    imgs_t, poses_t, dirs_cam_t, focal = load_data()
    tr_o, tr_d, tr_c = build_rays(imgs_t, poses_t, dirs_cam_t, list(range(90)))
    va_idx = list(range(90, 100))
    N_tr = tr_o.shape[0]

    configs = [
        ("H=10 L=4 sym+sun",          dict(H=10, L=4, w0=5.0)),
        ("H=12 L=3 sym+sun",          dict(H=12, L=3, w0=5.0)),
        ("H=12 L=4 sym+sun",          dict(H=12, L=4, w0=5.0)),
        ("H=12 L=5 sym+sun",          dict(H=12, L=5, w0=5.0)),
        ("H=12 L=4 sym+sun+xsun",     dict(H=12, L=4, w0=5.0, signed_x_sun=True)),
        ("H=12 L=4 sym+sun+gs",       dict(H=12, L=4, w0=5.0, per_step_scale=True)),
        ("H=14 L=4 sym+sun",          dict(H=14, L=4, w0=5.0)),
        ("H=16 L=3 sym+sun",          dict(H=16, L=3, w0=5.0)),
        ("H=16 L=4 sym+sun",          dict(H=16, L=4, w0=5.0)),
        ("H=16 L=5 sym+sun",          dict(H=16, L=5, w0=5.0)),
        ("H=20 L=4 sym+sun",          dict(H=20, L=4, w0=5.0)),
        ("H=24 L=4 sym+sun",          dict(H=24, L=4, w0=5.0)),
    ]

    steps = 3000
    batch = 2048
    n_samples = 28
    t_base = torch.linspace(2.84, 5.33, n_samples)
    dt = (5.33 - 2.84) / n_samples

    print(f"Sweeping {len(configs)} TiedSIREN configs ({steps} steps, batch={batch}, n={n_samples}, train 0..89 -> val 90..99)...")
    for name, kw in configs:
        torch.manual_seed(0)
        m = TiedSIREN(**kw)
        n_p = sum(p.numel() for p in m.parameters())
        opt = torch.optim.Adam(m.parameters(), lr=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
        t0 = time.perf_counter()
        for step in range(steps):
            idx = torch.randint(0, N_tr, (batch,))
            ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
            if step < steps - 250:
                t_j = t_base + (torch.rand(batch, n_samples) - 0.5) * dt
            else:
                t_j = t_base.expand(batch, n_samples)
            # Softplus early -> exact ReLU after 25% of training (zero dead-ReLU!)
            beta = 3.0 if step < 500 else (10.0 if step < 1000 else 0.0)
            pred = render(m, ro, rd, t_base, t_j, soft_beta=beta)
            loss = F.mse_loss(pred, gt)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        dt_s = time.perf_counter() - t0
        vm, vmin, vmax = eval_views(m, imgs_t, poses_t, dirs_cam_t, va_idx, n_samples=32)
        print(f"{name:<24s} | P={n_p:3d} | val={vm:5.2f} dB ({vmin:.2f}..{vmax:.2f}) | {dt_s:4.1f}s")
        # Save checkpoint for promising runs
        if vm >= 19.5:
            torch.save({"kw": kw, "state": m.state_dict(), "val": vm},
                       f"/Users/mazeyarmoeini/Desktop/dev/smolNeRF/experiments/golf/ckpt_{name.replace(' ','_').replace('=','')}.pt")

if __name__ == "__main__":
    main()
