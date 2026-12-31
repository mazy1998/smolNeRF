"""Fast CPU pure-NeRF architecture ablation on train_data.npz (train 0..89, val 90..99)."""
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(0)
np.random.seed(0)
device = torch.device("cpu")

# Load ONLY train_data.npz
d = np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
imgs_np = d["images"].astype(np.float32)
poses_np = d["poses"].astype(np.float32)
focal = float(d["focal"])

i_grid, j_grid = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
dirs_cam = np.stack([(i_grid - 50) / focal, -(j_grid - 50) / focal, -np.ones_like(i_grid)], -1).astype(np.float32)
dirs_cam_t = torch.tensor(dirs_cam)

tr_idx = list(range(90))
va_idx = list(range(90, 100))

imgs_t = torch.tensor(imgs_np)
poses_t = torch.tensor(poses_np)

def build_rays(indices):
    os_l, ds_l, cs_l = [], [], []
    for k in indices:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        os_l.append(p[:3, 3].expand(100, 100, 3).reshape(-1, 3))
        ds_l.append(rd.reshape(-1, 3))
        cs_l.append(imgs_t[k].reshape(-1, 3))
    return torch.cat(os_l), torch.cat(ds_l), torch.cat(cs_l)

tr_o, tr_d, tr_c = build_rays(tr_idx)
N_tr = tr_o.shape[0]

def volume_render(sr, cr, t_vals, ro, use_sun=False, sun_w=None, sun_b=1.0):
    dt = (t_vals[-1] - t_vals[0]) / max(1, len(t_vals) - 1)
    s = F.relu(sr) * dt
    c = torch.sigmoid(cr)
    T_end = torch.exp(-torch.cumsum(s, dim=-1))
    T_prev = torch.cat([torch.ones_like(T_end[..., :1]), T_end[..., :-1]], dim=-1)
    rgb = ((T_prev - T_end)[..., None] * c).sum(dim=-2)
    if use_sun and sun_w is not None:
        gain = sun_b + (ro * sun_w).sum(dim=-1, keepdim=True)
        rgb = rgb * F.relu(gain)
    return rgb

class TinySIREN(nn.Module):
    def __init__(self, H=16, L=2, tied=False, mirror=True, use_sun=True, w0=5.0, input_skip=False, signed_x_out=False):
        super().__init__()
        self.H = H; self.L = L; self.tied = tied
        self.mirror = mirror; self.use_sun = use_sun
        self.input_skip = input_skip; self.signed_x_out = signed_x_out
        self.W0 = nn.Parameter(torch.empty(3, H))
        self.b0 = nn.Parameter(torch.zeros(H))
        nn.init.uniform_(self.W0, -w0 / 3, w0 / 3)
        if tied:
            self.Wh = nn.Parameter(torch.empty(H, H))
            self.bh = nn.Parameter(torch.zeros(H))
            nn.init.uniform_(self.Wh, -math.sqrt(6 / H), math.sqrt(6 / H))
        else:
            self.Ws = nn.ParameterList()
            self.bs = nn.ParameterList()
            for _ in range(L - 1):
                W = nn.Parameter(torch.empty(H, H))
                b = nn.Parameter(torch.zeros(H))
                nn.init.uniform_(W, -math.sqrt(6 / H), math.sqrt(6 / H))
                self.Ws.append(W); self.bs.append(b)
        self.Wo = nn.Parameter(torch.empty(H, 4))
        self.bo = nn.Parameter(torch.tensor([-1.5, 0.2, 0.0, -0.5]))
        nn.init.uniform_(self.Wo, -math.sqrt(6 / H), math.sqrt(6 / H))
        if use_sun:
            self.sun_w = nn.Parameter(torch.tensor([0.022, -0.027, 0.032]))
            self.sun_b = nn.Parameter(torch.tensor(0.95))
        if signed_x_out:
            self.xs_w = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        x_orig = x
        if self.mirror:
            x = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        h0 = torch.sin(x @ self.W0 + self.b0)
        h = h0
        if self.tied:
            for _ in range(self.L - 1):
                z = h @ self.Wh + self.bh
                if self.input_skip: z = z + h0
                h = torch.sin(z)
        else:
            for W, b in zip(self.Ws, self.bs):
                z = h @ W + b
                if self.input_skip: z = z + h0
                h = torch.sin(z)
        out = h @ self.Wo + self.bo
        rgb = out[..., 1:]
        if self.signed_x_out:
            rgb = rgb + x_orig[..., :1] * self.xs_w
        return out[..., 0], rgb

class LowRankSIREN(nn.Module):
    """Factorized hidden layer Wh = U @ V (H->r->H) for fewer params per hidden width!"""
    def __init__(self, H=24, r=8, L=2, mirror=True, use_sun=True, w0=5.0, tied=False):
        super().__init__()
        self.mirror = mirror; self.use_sun = use_sun; self.L = L; self.tied = tied
        self.W0 = nn.Parameter(torch.empty(3, H))
        self.b0 = nn.Parameter(torch.zeros(H))
        nn.init.uniform_(self.W0, -w0 / 3, w0 / 3)
        self.U = nn.Parameter(torch.randn(H, r) * (1.0 / math.sqrt(H)))
        self.V = nn.Parameter(torch.randn(r, H) * (1.0 / math.sqrt(r)))
        self.bh = nn.Parameter(torch.zeros(H))
        if not tied and L > 2:
            self.U2 = nn.Parameter(torch.randn(H, r) * (1.0 / math.sqrt(H)))
            self.V2 = nn.Parameter(torch.randn(r, H) * (1.0 / math.sqrt(r)))
            self.bh2 = nn.Parameter(torch.zeros(H))
        self.Wo = nn.Parameter(torch.empty(H, 4))
        self.bo = nn.Parameter(torch.tensor([-1.5, 0.2, 0.0, -0.5]))
        nn.init.uniform_(self.Wo, -math.sqrt(6 / H), math.sqrt(6 / H))
        if use_sun:
            self.sun_w = nn.Parameter(torch.tensor([0.022, -0.027, 0.032]))
            self.sun_b = nn.Parameter(torch.tensor(0.95))

    def forward(self, x):
        if self.mirror:
            x = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        h0 = torch.sin(x @ self.W0 + self.b0)
        h = torch.sin((h0 @ self.U) @ self.V + self.bh + h0)
        if self.L > 2:
            if self.tied:
                h = torch.sin((h @ self.U) @ self.V + self.bh + h0)
            else:
                h = torch.sin((h @ self.U2) @ self.V2 + self.bh2 + h0)
        out = h @ self.Wo + self.bo
        return out[..., 0], out[..., 1:]

class DetRFFMLP(nn.Module):
    def __init__(self, Fdim=32, H=12, L=1, mirror=True, use_sun=True, scale=6.0, dual_phase=True):
        super().__init__()
        self.mirror = mirror; self.use_sun = use_sun; self.L = L; self.dual_phase = dual_phase
        idx = np.arange(3 * Fdim, dtype=np.float32).reshape(3, Fdim) + 1.0
        freq = np.exp(np.linspace(0.0, math.log(scale), Fdim)).astype(np.float32)
        B = np.sin(idx * idx * 1.6180339) * freq[None, :] * 3.0
        self.register_buffer("B", torch.tensor(B))
        in_d = 2 * Fdim if dual_phase else Fdim
        if L == 0:
            self.Wo = nn.Parameter(torch.randn(in_d, 4) * 0.1)
            self.bo = nn.Parameter(torch.tensor([-1.5, 0.2, 0.0, -0.5]))
        else:
            self.W1 = nn.Parameter(torch.empty(in_d, H))
            self.b1 = nn.Parameter(torch.zeros(H))
            nn.init.uniform_(self.W1, -math.sqrt(6 / in_d), math.sqrt(6 / in_d))
            self.Wo = nn.Parameter(torch.empty(H, 4))
            self.bo = nn.Parameter(torch.tensor([-1.5, 0.2, 0.0, -0.5]))
            nn.init.uniform_(self.Wo, -math.sqrt(6 / H), math.sqrt(6 / H))
        if use_sun:
            self.sun_w = nn.Parameter(torch.tensor([0.022, -0.027, 0.032]))
            self.sun_b = nn.Parameter(torch.tensor(0.95))

    def forward(self, x):
        if self.mirror:
            x = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        p = x @ self.B
        f = torch.cat([torch.sin(p), torch.cos(p)], dim=-1) if self.dual_phase else torch.sin(p)
        if self.L == 0:
            out = f @ self.Wo + self.bo
        else:
            out = torch.sin(f @ self.W1 + self.b1) @ self.Wo + self.bo
        return out[..., 0], out[..., 1:]

@torch.no_grad()
def eval_val(model, n_samples=32):
    t_vals = torch.linspace(2.84, 5.33, n_samples)
    psnrs = []
    for k in va_idx:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        o = p[:3, 3]
        x = o + rd[:, :, None] * t_vals[:, None]
        sr, cr = model(x)
        sw = model.sun_w if model.use_sun else None
        sb = model.sun_b if model.use_sun else 1.0
        rgb = volume_render(sr, cr, t_vals, o.expand(100, 100, 3), model.use_sun, sw, sb)
        mse = F.mse_loss(torch.clamp(rgb, 0.0, 1.0), imgs_t[k]).item()
        psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))

def train_run(name, model, steps=2000, batch=2048, n_samples=32, lr=1.5e-2):
    n_p = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    t_base = torch.linspace(2.84, 5.33, n_samples)
    dt = (5.33 - 2.84) / n_samples
    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(0, N_tr, (batch,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        if step < steps - 150:
            t_j = t_base + (torch.rand(batch, n_samples) - 0.5) * dt
        else:
            t_j = t_base.expand(batch, n_samples)
        x = ro[:, None, :] + rd[:, None, :] * t_j[:, :, None]
        sr, cr = model(x)
        sw = model.sun_w if model.use_sun else None
        sb = model.sun_b if model.use_sun else 1.0
        pred = volume_render(sr, cr, t_base, ro, model.use_sun, sw, sb)
        loss = F.mse_loss(pred, gt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    dt_s = time.perf_counter() - t0
    vm, vmin, vmax = eval_val(model, n_samples=32)
    print(f"{name:<38s} | P={n_p:4d} | val={vm:5.2f} dB ({vmin:.2f}..{vmax:.2f}) | {dt_s:4.1f}s")

configs = [
    ("SIREN H=12 L=2 sym+sun",           TinySIREN(H=12, L=2, tied=False, mirror=True,  use_sun=True,  w0=5.0)),
    ("SIREN H=12 L=2 NOsym NOsun",       TinySIREN(H=12, L=2, tied=False, mirror=False, use_sun=False, w0=5.0)),
    ("SIREN H=12 L=2 sym ONLY",          TinySIREN(H=12, L=2, tied=False, mirror=True,  use_sun=False, w0=5.0)),
    ("SIREN H=12 L=2 sun ONLY",          TinySIREN(H=12, L=2, tied=False, mirror=False, use_sun=True,  w0=5.0)),
    ("SIREN H=12 L=3 TIED+skip sym+sun", TinySIREN(H=12, L=3, tied=True,  mirror=True,  use_sun=True,  w0=5.0, input_skip=True)),
    ("SIREN H=12 L=4 TIED+skip sym+sun", TinySIREN(H=12, L=4, tied=True,  mirror=True,  use_sun=True,  w0=5.0, input_skip=True)),
    ("SIREN H=16 L=2 sym+sun",           TinySIREN(H=16, L=2, tied=False, mirror=True,  use_sun=True,  w0=5.0)),
    ("SIREN H=16 L=3 TIED+skip sym+sun", TinySIREN(H=16, L=3, tied=True,  mirror=True,  use_sun=True,  w0=5.0, input_skip=True)),
    ("SIREN H=16 L=3 ind+skip sym+sun",  TinySIREN(H=16, L=3, tied=False, mirror=True,  use_sun=True,  w0=5.0, input_skip=True)),
    ("SIREN H=20 L=2 sym+sun",           TinySIREN(H=20, L=2, tied=False, mirror=True,  use_sun=True,  w0=5.0)),
    ("LowRank H=24 r=6 L=3 TIED",        LowRankSIREN(H=24, r=6, L=3, tied=True)),
    ("LowRank H=32 r=6 L=3 TIED",        LowRankSIREN(H=32, r=6, L=3, tied=True)),
    ("DetRFF F=64 L=0 linear sym+sun",   DetRFFMLP(Fdim=64, H=0,  L=0, mirror=True, use_sun=True, scale=6.0, dual_phase=True)),
    ("DetRFF F=32 H=12 L=1 sym+sun",     DetRFFMLP(Fdim=32, H=12, L=1, mirror=True, use_sun=True, scale=6.0, dual_phase=True)),
    ("DetRFF F=48 H=16 L=1 sym+sun",     DetRFFMLP(Fdim=48, H=16, L=1, mirror=True, use_sun=True, scale=6.0, dual_phase=False)),
]

print(f"Running {len(configs)} fast CPU ablations (2000 steps, batch=2048, n=32, train 0..89 -> val 90..99)...\n")
for name, m in configs:
    train_run(name, m, steps=2000, batch=2048, n_samples=32, lr=1.5e-2)
