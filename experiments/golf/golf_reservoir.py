"""Zero-Byte-Reservoir TiedSIREN pure-NeRF trainer + PTQ + multi-codec packer + direct ASCII byte polish!
Key insight:
  Wh (the HxH recurrent mixing matrix!) is generated deterministically in ~40 bytes of code:
      R = sin(arange(1, H*H+1).reshape(H, H)**2) * s_r
  So:
    1) ZERO learned bytes for Wh (55-75% of all parameters eliminated!)
    2) ZERO quantization noise in the L-step recurrent sin loop (exact float64 R!)
    3) ALL learned weights fit in ONE matrix Q of shape (9, H) -> ZERO .reshape()/split() boilerplate!
         Q[0]   : b0 (H,)
         Q[1:4] : W0 (3, H)  (multiplied by w0_mul, e.g. 2)
         Q[4]   : bh (H,)
         Q[5:9] : Wo.T (4, H)
  Uses back-to-front zero-T exact NeRF renderer (-10 B), 'B' dtype (-1 B), no trailing newline (-1 B).
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

def load_data():
    d = np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    i_g, j_g = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dirs_cam = np.stack([(i_g - 50) / focal, -(j_g - 50) / focal, -np.ones_like(i_g)], -1).astype(np.float32)
    return torch.tensor(imgs), torch.tensor(poses), torch.tensor(dirs_cam), focal

def build_rays(imgs_t, poses_t, dirs_cam_t, idxs):
    os_l, ds_l, cs_l = [], [], []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        os_l.append(p[:3, 3].expand(100, 100, 3).reshape(-1, 3))
        ds_l.append(rd.reshape(-1, 3))
        cs_l.append(imgs_t[k].reshape(-1, 3))
    return torch.cat(os_l), torch.cat(ds_l), torch.cat(cs_l)

def make_R_np(H, res_gain=1.5):
    idx = np.arange(1, H * H + 1, dtype=np.float64).reshape(H, H)
    W = np.sin(idx * idx)
    # Use clean 2-decimal scalar multiplier s_r matching exact submission code!
    s_r = round(float(res_gain / (np.std(W) * math.sqrt(H))), 2)
    return (W * s_r).astype(np.float32), s_r

class ReservoirSIREN(nn.Module):
    def __init__(self, H=24, L=5, w0=5.0, w0_mul=2.0, res_gain=1.5, w_clip=2.0):
        super().__init__()
        self.H = H; self.L = L; self.w0_mul = w0_mul; self.w_clip = w_clip
        R_np, s_r = make_R_np(H, res_gain)
        self.s_r = s_r
        self.register_buffer("R", torch.tensor(R_np))
        Q = torch.empty(9, H)
        nn.init.zeros_(Q[0])
        nn.init.uniform_(Q[1:4], -w0 / (3 * w0_mul), w0 / (3 * w0_mul))
        nn.init.zeros_(Q[4])
        nn.init.uniform_(Q[5:], -math.sqrt(6 / H), math.sqrt(6 / H))
        self.Q = nn.Parameter(Q.clamp(-w_clip, w_clip))
        self.S = nn.Parameter(torch.tensor([0.05, -0.04, 0.13]))

    def forward(self, x, Q_use=None):
        Q = self.Q if Q_use is None else Q_use
        x = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        g = torch.sin(x @ Q[1:4] * self.w0_mul + Q[0])
        h = g
        for _ in range(self.L):
            h = torch.sin(h @ self.R + Q[4] + g)
        out = h @ Q[5:].T
        return out[..., 0], out[..., 1:]

def render(model, ro, rd, t_vals, dt_q=1/12, soft_beta=0.0, Q_use=None):
    x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_vals.unsqueeze(-1)
    sr, cr = model(x, Q_use=Q_use)
    s = (F.softplus(sr, beta=soft_beta) if soft_beta > 0 else F.relu(sr)) * dt_q
    c = torch.sigmoid(cr)
    Te = torch.exp(-torch.cumsum(s, dim=-1))
    Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
    rgb = ((Tp - Te).unsqueeze(-1) * c).sum(dim=-2)
    return rgb * F.relu(1.0 + (ro * model.S).sum(dim=-1, keepdim=True))

def fmt_f(v, digits=2):
    s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    if s.startswith("0."): s = s[1:]
    if s.startswith("-0."): s = "-" + s[2:]
    return s if s else "0"

def make_b92_literal(vals):
    raw = bytes(int(v) + 35 for v in vals)
    assert all(35 <= b <= 126 for b in raw)
    assert not raw.endswith(b"\\")
    return 'rb"' + raw.decode("ascii") + '"'

def make_b95_literal(vals):
    raw = bytes(int(v) + 32 for v in vals)
    assert all(32 <= b <= 126 for b in raw)
    for q in (b'"""', b"'''"):
        if q not in raw and not raw.endswith(q[:1]) and not raw.endswith(b"\\"):
            return "rb" + q.decode("ascii") + raw.decode("ascii") + q.decode("ascii")
    raise ValueError("Triple-quote collision")

def encode_res(q_idx_2d, H, L, n_s, s_r, S_vec, K=92, div=23, codec="b92", w0_mul=2.0):
    flat = q_idx_2d.reshape(-1).astype(int).copy()
    P = 9 * H
    assert len(flat) == P
    half = (K - 1) / 2.0
    if codec == "b92":
        if flat[-1] == 57: flat[-1] = 56
        lit = make_b92_literal(flat)
        off_s = fmt_f((35 + half) / div, 2)
        if abs((35 + half) / div - float(off_s)) < 0.005:
            q_expr = f"q=frombuffer({lit},'B').reshape(9,{H})/{fmt_f(div,1)}-{off_s}"
        else:
            q_expr = f"q=((frombuffer({lit},'B')-{fmt_f(35+half,1)})/{fmt_f(div,1)}).reshape(9,{H})"
    elif codec == "b95":
        lit = make_b95_literal(flat)
        off_s = fmt_f((32 + half) / div, 2)
        if abs((32 + half) / div - float(off_s)) < 0.005:
            q_expr = f"q=frombuffer({lit},'B').reshape(9,{H})/{fmt_f(div,1)}-{off_s}"
        else:
            q_expr = f"q=((frombuffer({lit},'B')-{fmt_f(32+half,1)})/{fmt_f(div,1)}).reshape(9,{H})"
    elif codec == "nonary2":
        assert K == 9
        fp = np.append(flat, 0) if P % 2 else flat
        m = len(fp) // 2
        vals = fp[:m] + 9 * fp[m:]
        if vals[-1] == 57: vals[-1] = 56
        lit = make_b92_literal(vals)
        q_expr = f"d=frombuffer({lit},'B')-35;q=((r_[d%9,d//9][:{P}]-4.)/{fmt_f(div,1)}).reshape(9,{H})"
    elif codec == "bigint95":
        n = 0
        for v in reversed(flat.tolist()):
            n = n * K + int(v)
        digs = []
        while n > 0:
            n, rem = divmod(n, 95)
            digs.append(rem)
        lit = make_b95_literal(list(reversed(digs)))
        q_expr = (f"n=0\nfor b in {lit}:n=n*95+b-32\na=[]\n"
                  f"for _ in[0]*{P}:a+=[n%{K}];n//={K}\n"
                  f"q=((array(a)-{fmt_f(half,1)})/{fmt_f(div,1)}).reshape(9,{H})")
    else:
        raise ValueError(codec)

    S_str = ",".join(fmt_f(float(v), 2) for v in S_vec)
    sr_str = fmt_f(s_r, 2)
    w0_s = f"*{fmt_f(w0_mul,1)}" if abs(w0_mul - 1.0) > 1e-6 else ""
    src = (
        f"from numpy import*\n"
        f"y,x=mgrid[-50:50,-50:50]\n"
        f"{q_expr}\n"
        f"R=sin(arange(1,{H*H+1}).reshape({H},{H})**2)*{sr_str}\n"
        f"def r(p,f):\n"
        f" c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0\n"
        f" for t in r_[5.3:2.8:{n_s}j]:\n"
        f"  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]{w0_s}+q[0])\n"
        f"  for _ in' '*{L}:h=sin(h@R+q[4]+g)\n"
        f"  u=h@q[5:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))\n"
        f" return o*(1+c@[{S_str}])"
    )
    return src

@torch.no_grad()
def eval_val(m, imgs_t, poses_t, dirs_cam_t, idxs, n_s=32, Q_use=None):
    t_vals = torch.linspace(2.8, 5.3, n_s)
    ps = []
    for k in idxs:
        p = poses_t[k]; rd = dirs_cam_t @ p[:3, :3].T; o = p[:3, 3].expand(100, 100, 3)
        rgb = render(m, o, rd, t_vals.expand(100, 100, n_s), dt_q=1/12, Q_use=Q_use)
        ps.append(-10 * math.log10(max(F.mse_loss(rgb.clamp(0, 1), imgs_t[k]).item(), 1e-10)))
    return float(np.mean(ps)), float(np.min(ps)), float(np.max(ps))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--L", type=int, default=5)
    ap.add_argument("--res-gain", type=float, default=1.5)
    ap.add_argument("--w0-mul", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--K", type=int, default=92)
    ap.add_argument("--div", type=float, default=23.0)
    ap.add_argument("--codec", default="b92")
    ap.add_argument("--all100", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    imgs_t, poses_t, dirs_cam_t, focal = load_data()
    tr_idx = list(range(100)) if args.all100 else list(range(90))
    va_idx = list(range(90, 100))
    tr_o, tr_d, tr_c = build_rays(imgs_t, poses_t, dirs_cam_t, tr_idx)
    N_tr = tr_o.shape[0]

    w_max = ((args.K - 1) / 2.0) / args.div
    m = ReservoirSIREN(H=args.H, L=args.L, w0_mul=args.w0_mul, res_gain=args.res_gain, w_clip=w_max)
    P = m.Q.numel()
    t_base = torch.linspace(2.8, 5.3, args.n_samples)
    dt_j = (5.3 - 2.8) / args.n_samples
    opt = torch.optim.Adam(m.parameters(), lr=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-4)

    t0 = time.perf_counter()
    for step in range(args.steps):
        idx = torch.randint(0, N_tr, (2048,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        t_j = t_base + (torch.rand(2048, args.n_samples) - 0.5) * dt_j if step < args.steps - 300 else t_base.expand(2048, args.n_samples)
        beta = 3.0 if step < 400 else (10.0 if step < 900 else 0.0)
        pred = render(m, ro, rd, t_j, dt_q=1/12, soft_beta=beta)
        loss = F.mse_loss(pred, gt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            m.Q.clamp_(-w_max, w_max)

    vm, vmin, vmax = eval_val(m, imgs_t, poses_t, dirs_cam_t, va_idx, n_s=args.n_samples)
    print(f"[Res Cont] H={args.H} L={args.L} g={args.res_gain} s_r={m.s_r} P={P} | val={vm:.3f} dB ({vmin:.2f}..{vmax:.2f}) | {time.perf_counter()-t0:.1f}s")

    # Save continuous checkpoint BEFORE quantization!
    ckpt_path = args.out.replace(".py", ".pt").replace("/submissions/", "/experiments/golf/")
    torch.save({"args": vars(args), "state": m.state_dict(), "s_r": m.s_r, "val": vm}, ckpt_path)

    # PTQ (NO destructive STE QAT!) -> test best div/K!
    with torch.no_grad():
        S_r = np.round(m.S.numpy(), 2)
        m.S.copy_(torch.tensor(S_r))
        half = (args.K - 1) / 2.0
        q_idx = torch.round(torch.clamp(m.Q * args.div + half, 0, args.K - 1)).long().numpy()
        if args.codec == "b92" and q_idx.reshape(-1)[-1] == 57:
            q_idx.reshape(-1)[-1] = 56
        Q_exact = torch.tensor((q_idx.astype(np.float32) - half) / args.div)
        vmq, vminq, vmaxq = eval_val(m, imgs_t, poses_t, dirs_cam_t, va_idx, n_s=args.n_samples, Q_use=Q_exact)
    print(f"[Res PTQ ] K={args.K} div={args.div} S={S_r.tolist()} | val={vmq:.3f} dB ({vminq:.2f}..{vmaxq:.2f}) (drop={vm-vmq:.3f} dB)")

    src = encode_res(q_idx, args.H, args.L, args.n_samples, m.s_r, S_r, K=args.K, div=args.div, codec=args.codec, w0_mul=args.w0_mul)
    with open(args.out, "w", encoding="ascii") as fp:
        fp.write(src)
    print(f"Wrote {args.out}: {len(src)} bytes!")

if __name__ == "__main__":
    main()
