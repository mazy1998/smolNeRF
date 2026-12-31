"""Test ZERO-BYTE-RESERVOIR Weight-Tied SIREN pure-NeRF!
Idea: Wh (the HxH recurrent mixing matrix, 55-75% of all params!) is generated
deterministically in ~25 bytes of code (0 learned bytes!), e.g.:
    Wh = sin(arange(H*H).reshape(H,H)**2) * s_res
OR Cranmer-style learned 1-byte-per-row hash:
    Wh = sin(b[:,None]**c_[1:H+1]) * s_res
So ONLY W0(3,H), b0(H), bh(H), Wo(4,H) = 9*H learned floats!
  H=12 -> 108 floats! (~440 B total!)
  H=16 -> 144 floats! (~480 B total!)
  H=20 -> 180 floats! (~520 B total!)
  H=24 -> 216 floats! (~560 B total!)
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

d = np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
imgs_t = torch.tensor(d["images"].astype(np.float32))
poses_t = torch.tensor(d["poses"].astype(np.float32))
focal = float(d["focal"])
i_g, j_g = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
dirs_cam_t = torch.tensor(np.stack([(i_g - 50) / focal, -(j_g - 50) / focal, -np.ones_like(i_g)], -1).astype(np.float32))

def build_rays(idxs):
    os_l, ds_l, cs_l = [], [], []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        os_l.append(p[:3, 3].expand(100, 100, 3).reshape(-1, 3))
        ds_l.append(rd.reshape(-1, 3))
        cs_l.append(imgs_t[k].reshape(-1, 3))
    return torch.cat(os_l), torch.cat(ds_l), torch.cat(cs_l)

tr_o, tr_d, tr_c = build_rays(list(range(90)))
va_idx = list(range(90, 100))
N_tr = tr_o.shape[0]

def make_reservoir(H, kind="sin_sq", scale=None):
    # Scale so spectral norm / variance matches SIREN init sqrt(6/H)
    if scale is None:
        scale = math.sqrt(2.0 / H)
    idx = np.arange(H * H, dtype=np.float64).reshape(H, H) + 1.0
    if kind == "sin_sq":
        W = np.sin(idx * idx)
    elif kind == "cos_ij":
        W = np.cos(np.arange(1, H + 1)[:, None] * np.arange(1, H + 1)[None, :])
    elif kind == "sin_pow":
        # Normalized pseudo-random
        W = np.sin(idx * 12.9898 + idx.T * 78.233)
    # Match exact scale
    W = W / np.std(W) * (1.0 / math.sqrt(H))
    return torch.tensor(W.astype(np.float32))

class ReservoirTiedSIREN(nn.Module):
    def __init__(self, H=16, L=5, w0=5.0, res_kind="sin_sq", res_gain=1.0, use_bh=True, w_clip=2.5):
        super().__init__()
        self.H = H; self.L = L; self.use_bh = use_bh; self.w_clip = w_clip
        R = make_reservoir(H, res_kind)
        self.register_buffer("R", R)
        self.res_gain = res_gain
        # All learned weights in ONE matrix Q of shape (9, H) (or (8,H) without bh):
        # Q[0]=b0, Q[1:4]=W0, Q[4]=bh, Q[5:9]=Wo.T
        nrows = 9 if use_bh else 8
        Q = torch.empty(nrows, H)
        nn.init.zeros_(Q[0])
        nn.init.uniform_(Q[1:4], -w0 / 3, w0 / 3)
        if use_bh:
            nn.init.zeros_(Q[4])
            nn.init.uniform_(Q[5:], -math.sqrt(6 / H), math.sqrt(6 / H))
        else:
            nn.init.uniform_(Q[4:], -math.sqrt(6 / H), math.sqrt(6 / H))
        self.Q = nn.Parameter(Q)
        self.S = nn.Parameter(torch.tensor([0.05, -0.04, 0.13]))

    def forward(self, x):
        x = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        g = torch.sin(x @ self.Q[1:4] + self.Q[0])
        h = g
        Wh = self.R * self.res_gain
        if self.use_bh:
            bh = self.Q[4]
            for _ in range(self.L):
                h = torch.sin(h @ Wh + bh + g)
            out = h @ self.Q[5:].T
        else:
            for _ in range(self.L):
                h = torch.sin(h @ Wh + g)
            out = h @ self.Q[4:].T
        return out[..., 0], out[..., 1:]

def render(model, ro, rd, t_vals, dt_q=1/12, soft_beta=0.0):
    x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_vals.unsqueeze(-1)
    sr, cr = model(x)
    s = (F.softplus(sr, beta=soft_beta) if soft_beta > 0 else F.relu(sr)) * dt_q
    c = torch.sigmoid(cr)
    Te = torch.exp(-torch.cumsum(s, dim=-1))
    Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
    rgb = ((Tp - Te).unsqueeze(-1) * c).sum(dim=-2)
    return rgb * F.relu(1.0 + (ro * model.S).sum(dim=-1, keepdim=True))

@torch.no_grad()
def eval_val(model, n_s=32):
    t_vals = torch.linspace(2.8, 5.3, n_s)
    ps = []
    for k in va_idx:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        o = p[:3, 3].expand(100, 100, 3)
        rgb = render(model, o, rd, t_vals.expand(100, 100, n_s))
        mse = F.mse_loss(torch.clamp(rgb, 0, 1), imgs_t[k]).item()
        ps.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(ps)), float(np.min(ps)), float(np.max(ps))

# Also test: learned diagonal scale (H weights) or learned scalar gain (1 weight) on Reservoir Wh!
configs = [
    ("Res H=12 L=4 sin_sq g=1.0",  dict(H=12, L=4, res_kind="sin_sq", res_gain=1.0)),
    ("Res H=16 L=4 sin_sq g=1.0",  dict(H=16, L=4, res_kind="sin_sq", res_gain=1.0)),
    ("Res H=16 L=5 sin_sq g=1.5",  dict(H=16, L=5, res_kind="sin_sq", res_gain=1.5)),
    ("Res H=20 L=4 sin_sq g=1.0",  dict(H=20, L=4, res_kind="sin_sq", res_gain=1.0)),
    ("Res H=24 L=4 sin_sq g=1.0",  dict(H=24, L=4, res_kind="sin_sq", res_gain=1.0)),
    ("Res H=24 L=5 sin_sq g=1.5",  dict(H=24, L=5, res_kind="sin_sq", res_gain=1.5)),
    ("Res H=32 L=4 sin_sq g=1.2",  dict(H=32, L=4, res_kind="sin_sq", res_gain=1.2)),
    ("Res H=40 L=3 sin_sq g=1.2",  dict(H=40, L=3, res_kind="sin_sq", res_gain=1.2)),
    ("Res H=48 L=3 sin_sq g=1.2",  dict(H=48, L=3, res_kind="sin_sq", res_gain=1.2)),
]

steps = 2500
batch = 2048
n_s = 28
t_base = torch.linspace(2.8, 5.3, n_s)
dt_j = (5.3 - 2.8) / n_s
print(f"Testing {len(configs)} ZERO-BYTE-RESERVOIR TiedSIREN pure-NeRFs ({steps} steps, train 0..89 -> val 90..99)...")
for name, kw in configs:
    torch.manual_seed(0)
    m = ReservoirTiedSIREN(**kw)
    P = m.Q.numel()
    opt = torch.optim.Adam(m.parameters(), lr=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8e-4)
    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(0, N_tr, (batch,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        t_j = t_base + (torch.rand(batch, n_s) - 0.5) * dt_j if step < steps - 200 else t_base.expand(batch, n_s)
        beta = 3.0 if step < 400 else (10.0 if step < 800 else 0.0)
        pred = render(m, ro, rd, t_j, dt_q=1/12, soft_beta=beta)
        loss = F.mse_loss(pred, gt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    vm, vmin, vmax = eval_val(m, n_s=32)
    print(f"  {name:<28s} | learned P={P:3d} (est tot ~{P+380:3d} B) | val={vm:5.2f} dB ({vmin:.2f}..{vmax:.2f}) | {time.perf_counter()-t0:.1f}s")
    if vm >= 19.3:
        torch.save({"kw": kw, "state": m.state_dict(), "val": vm},
                   f"/Users/mazeyarmoeini/Desktop/dev/smolNeRF/experiments/golf/res_{name.replace(' ','_').replace('=','')}.pt")
