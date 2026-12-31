"""Zero-reshape single-matrix (H+9, H) TiedSIREN pure-NeRF trainer + ultra-golfed serializer.
Key tricks:
  - Single matrix Q of shape (H+9, H): ZERO .reshape()/split() boilerplate!
      Q[0]       : b0 (H,)
      Q[1:4]     : W0 (3, H)   (optionally multiplied by w0_mul, e.g. 2, to equalize dynamic range!)
      Q[4]       : bh (H,)
      Q[5:5+H]   : Wh (H, H)
      Q[5+H:9+H] : Wo.T (4, H) (optionally divided by wo_div, e.g. 2, for finer density/rgb precision!)
  - X-mirror symmetry abs(x) + global sun shading *(1+c@S)
  - Optional exact `eval` over b92 / b95 / nonary2 / bigint95 / rans95 (safe freq sum=256!)
  - Direct discrete byte-level coordinate-descent polish option (--polish)
"""
import argparse
import math
import time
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

def build_rays(imgs_t, poses_t, dirs_cam_t, idxs):
    os_l, ds_l, cs_l = [], [], []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        os_l.append(p[:3, 3].expand(100, 100, 3).reshape(-1, 3))
        ds_l.append(rd.reshape(-1, 3))
        cs_l.append(imgs_t[k].reshape(-1, 3))
    return torch.cat(os_l), torch.cat(ds_l), torch.cat(cs_l)

class SingleMatrixTiedSIREN(nn.Module):
    def __init__(self, H=10, L=5, w0=5.0, w0_mul=2.0, wo_div=1.0, sigma_mul=1.0,
                 rgb_act="sig", mirror=True, use_bo=False, w_clip=1.5, xsun=False):
        super().__init__()
        self.H = H; self.L = L; self.w0_mul = w0_mul; self.wo_div = wo_div
        self.sigma_mul = sigma_mul; self.rgb_act = rgb_act; self.mirror = mirror
        self.use_bo = use_bo; self.w_clip = w_clip; self.xsun = xsun
        Q = torch.empty(H + 9, H)
        nn.init.zeros_(Q[0])
        nn.init.uniform_(Q[1:4], -w0 / (3 * w0_mul), w0 / (3 * w0_mul))
        nn.init.zeros_(Q[4])
        nn.init.uniform_(Q[5:5+H], -math.sqrt(6 / H), math.sqrt(6 / H))
        nn.init.uniform_(Q[5+H:], -math.sqrt(6 / H) * wo_div, math.sqrt(6 / H) * wo_div)
        self.Q = nn.Parameter(Q.clamp(-w_clip, w_clip))
        self.S = nn.Parameter(torch.tensor([0.05, -0.04, 0.13]))
        self.bo = nn.Parameter(torch.tensor([0.2, 0.2, 0.0, -0.5])) if use_bo else None
        self.sx = nn.Parameter(torch.tensor(0.2)) if xsun else None

    def forward(self, x, Q_use=None):
        Q = self.Q if Q_use is None else Q_use
        x_orig = x
        if self.mirror:
            x = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        H = self.H
        g = torch.sin(x @ Q[1:4] * self.w0_mul + Q[0])
        h = g
        for _ in range(self.L):
            h = torch.sin(h @ Q[5:5+H] + Q[4] + g)
        out = h @ Q[5+H:].T / self.wo_div
        if self.bo is not None:
            out = out + self.bo
        sr, cr = out[..., 0] * self.sigma_mul, out[..., 1:]
        if self.sx is not None:
            cr = cr + x_orig[..., :1] * self.sx
        return sr, cr

def render(model, ro, rd, t_vals, dt_q, soft_beta=0.0, Q_use=None):
    x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_vals.unsqueeze(-1)
    sr, cr = model(x, Q_use=Q_use)
    s = (F.softplus(sr, beta=soft_beta) if soft_beta > 0 else F.relu(sr)) * dt_q
    c = torch.sigmoid(cr) if model.rgb_act == "sig" else torch.clamp(cr, 0.0, 1.0)
    Te = torch.exp(-torch.cumsum(s, dim=-1))
    Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
    rgb = ((Tp - Te).unsqueeze(-1) * c).sum(dim=-2)
    return rgb * F.relu(1.0 + (ro * model.S).sum(dim=-1, keepdim=True))

def quant_lin_ste(Q, K, div):
    half = (K - 1) / 2.0
    idx = torch.round(torch.clamp(Q * div + half, 0.0, float(K - 1)))
    Qq = (idx - half) / div
    return Q + (Qq - Q).detach(), idx.long()

def fmt_f(v, digits=2):
    s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    if s.startswith("0."): s = s[1:]
    if s.startswith("-0."): s = "-" + s[2:]
    return s if s else "0"

def make_b92_literal(vals_0_91):
    raw = bytes(int(v) + 35 for v in vals_0_91)
    assert all(35 <= b <= 126 for b in raw), f"out of range: {min(raw)}..{max(raw)}"
    assert not raw.endswith(b"\\"), "trailing backslash"
    return 'rb"' + raw.decode("ascii") + '"'

def make_b95_literal(vals_0_94):
    raw = bytes(int(v) + 32 for v in vals_0_94)
    assert all(32 <= b <= 126 for b in raw)
    for q in (b'"""', b"'''"):
        if q not in raw and not raw.endswith(q[:1]) and not raw.endswith(b"\\"):
            return "rb" + q.decode("ascii") + raw.decode("ascii") + q.decode("ascii")
    raise ValueError("Triple-quote collision")

def build_rans_freqs(flat, K, M=256):
    counts = np.bincount(flat, minlength=K).astype(np.float64)
    if K >= M:
        raise ValueError("K >= M for rANS")
    # Ensure every symbol gets >= 1 and sum == M (safe, never <= 0!)
    freqs = np.maximum(1, np.floor(counts * (M - K) / max(1.0, counts.sum()) + 1.0)).astype(int)
    # Wait: floor(counts*(M-K)/N) sums <= M-K, so freqs sums <= M!
    rem = M - int(freqs.sum())
    if rem > 0:
        # Add leftover to symbols with largest fractional part
        frac = counts * (M - K) / max(1.0, counts.sum()) - np.floor(counts * (M - K) / max(1.0, counts.sum()))
        order = np.argsort(-frac)
        for j in order[:rem]:
            freqs[j] += 1
    assert freqs.sum() == M and freqs.min() >= 1
    return freqs

def encode_single_matrix(idxs_2d, H, L, n_samples, dt_q, S_vec, K=92, div=30,
                         codec="b92", w0_mul=2.0, wo_div=1.0, rgb_act="sig",
                         bo_vec=None, sx_val=None):
    flat = idxs_2d.reshape(-1).astype(int).copy()
    rows = H + 9
    P = rows * H
    assert len(flat) == P
    half = (K - 1) / 2.0

    if codec == "b92":
        if flat[-1] == 57: flat[-1] = 56  # avoid trailing '\' (92 = 35+57)
        lit = make_b92_literal(flat)
        off_s = fmt_f((35 + half) / div, 2)
        # Check exact offset match! Note (a - (35+half))/div vs a/div - (35+half)/div
        # If (35+half)/div is clean (e.g. 80.5/18 vs 4.5), prefer exact when off_s rounds!
        if abs((35 + half) / div - float(off_s)) < 0.02:
            q_expr = f"q=frombuffer({lit},'B').reshape({rows},{H})/{fmt_f(div,1)}-{off_s}"
        else:
            q_expr = f"q=((frombuffer({lit},'B')-{fmt_f(35+half,1)})/{fmt_f(div,1)}).reshape({rows},{H})"
    elif codec == "b95":
        lit = make_b95_literal(flat)
        off_s = fmt_f((32 + half) / div, 2)
        if abs((32 + half) / div - float(off_s)) < 0.02:
            q_expr = f"q=frombuffer({lit},'B').reshape({rows},{H})/{fmt_f(div,1)}-{off_s}"
        else:
            q_expr = f"q=((frombuffer({lit},'B')-{fmt_f(32+half,1)})/{fmt_f(div,1)}).reshape({rows},{H})"
    elif codec == "nonary2":
        assert K == 9
        if P % 2: flat_p = np.append(flat, 0)
        else: flat_p = flat
        m = len(flat_p) // 2
        vals = flat_p[:m] + 9 * flat_p[m:]
        if vals[-1] == 57: vals[-1] = 56
        lit = make_b92_literal(vals)
        q_expr = f"d=frombuffer({lit},'B')-35;q=((r_[d%9,d//9][:{P}]-4.)/{fmt_f(div,1)}).reshape({rows},{H})"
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
                  f"q=((array(a)-{fmt_f(half,1)})/{fmt_f(div,1)}).reshape({rows},{H})")
    elif codec == "rans95":
        freqs = build_rans_freqs(flat, K, M=256)
        cum = [0]
        for fv in freqs: cum.append(cum[-1] + int(fv))
        out = []; x = 95 * 256
        for s in reversed(flat.tolist()):
            fv, cv = int(freqs[s]), cum[s]
            while x >= 9025 * fv:
                out.append(x % 95); x //= 95
            x = (x // fv) * 256 + cv + (x % fv)
        for _ in range(4):
            out.append(x % 95); x //= 95
        lit = make_b95_literal(list(reversed(out)))
        if freqs.max() < 95:
            flit = make_b95_literal(freqs.tolist())
            F_expr = f"F=frombuffer({flit},'u1')-32"
        else:
            F_expr = f"F={freqs.tolist()}"
        q_expr = (f"g=iter({lit});x=0;{F_expr};a=[]\n"
                  f"for _ in[0]*{P}:\n"
                  f" while x<24320:x=x*95+next(g)-32\n"
                  f" r=x&255;s=c=0\n"
                  f" while c+F[s]<=r:c+=F[s];s+=1\n"
                  f" x=(x>>8)*F[s]+r-c;a+=[s]\n"
                  f"q=((array(a)-{fmt_f(half,1)})/{fmt_f(div,1)}).reshape({rows},{H})")
    else:
        raise ValueError(codec)

    S_str = ",".join(fmt_f(float(v), 2) for v in S_vec)
    w0_s = f"*{fmt_f(w0_mul,1)}" if abs(w0_mul - 1.0) > 1e-6 else ""
    wo_s = f"/{fmt_f(wo_div,1)}" if abs(wo_div - 1.0) > 1e-6 else ""
    bo_s = ("+[" + ",".join(fmt_f(float(v), 2) for v in bo_vec) + "]") if bo_vec is not None else ""
    dt_mul = "/12" if abs(dt_q - 1/12) < 0.005 else f"*{fmt_f(dt_q,2)}"
    if rgb_act == "sig":
        rgb_line = f"u=h@q[{5+H}:].T{wo_s}{bo_s};e=exp(-u[:,:,:1].clip(0){dt_mul});o=o*e+(1-e)/(1+exp(-u[:,:,1:]))"
    else:
        rgb_line = f"u=h@q[{5+H}:].T{wo_s}{bo_s};e=exp(-u[:,:,:1].clip(0){dt_mul});o=o*e+(1-e)*u[:,:,1:].clip(0,1)"
    src = (
        f"from numpy import*\n"
        f"y,x=mgrid[-50:50,-50:50]\n"
        f"{q_expr}\n"
        f"def r(p,f):\n"
        f" c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0\n"
        f" for t in r_[5.3:2.8:{n_samples}j]:\n"
        f"  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]{w0_s}+q[0])\n"
        f"  for _ in' '*{L}:h=sin(h@q[5:{5+H}]+q[4]+g)\n"
        f"  {rgb_line}\n"
        f" return o*(1+c@[{S_str}])"
    )
    return src

@torch.no_grad()
def eval_model(model, imgs_t, poses_t, dirs_cam_t, idxs, n_samples=32, dt_q=1/12, Q_use=None):
    t_vals = torch.linspace(2.8, 5.3, n_samples)
    psnrs = []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        o = p[:3, 3].expand(100, 100, 3)
        rgb = render(model, o, rd, t_vals.expand(100, 100, n_samples), dt_q, soft_beta=0.0, Q_use=Q_use)
        mse = F.mse_loss(torch.clamp(rgb, 0.0, 1.0), imgs_t[k]).item()
        psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=12)
    ap.add_argument("--L", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--qat-steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--K", type=int, default=92)
    ap.add_argument("--div", type=float, default=30.0)
    ap.add_argument("--w0-mul", type=float, default=2.0)
    ap.add_argument("--wo-div", type=float, default=1.0)
    ap.add_argument("--codec", default="b92")
    ap.add_argument("--rgb-act", default="sig", choices=["sig", "clip"])
    ap.add_argument("--use-bo", action="store_true")
    ap.add_argument("--all100", action="store_true")
    ap.add_argument("--l1", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-2)
    ap.add_argument("--qat-lr", type=float, default=2e-3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    imgs_t, poses_t, dirs_cam_t, focal = load_data()
    tr_idx = list(range(100)) if args.all100 else list(range(90))
    va_idx = list(range(90, 100))
    tr_o, tr_d, tr_c = build_rays(imgs_t, poses_t, dirs_cam_t, tr_idx)
    N_tr = tr_o.shape[0]

    n_s = args.n_samples
    dt_q = 1.0 / 12.0 if n_s == 32 else round((5.3 - 2.8) / (n_s - 1), 2)
    t_base = torch.linspace(2.8, 5.3, n_s)
    dt_j = (5.3 - 2.8) / n_s
    w_max = ((args.K - 1) / 2.0) / args.div

    m = SingleMatrixTiedSIREN(H=args.H, L=args.L, w0_mul=args.w0_mul, wo_div=args.wo_div,
                              rgb_act=args.rgb_act, use_bo=args.use_bo, w_clip=w_max)
    P = m.Q.numel()
    opt = torch.optim.Adam(m.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=8e-4)

    t0 = time.perf_counter()
    for step in range(args.steps):
        idx = torch.randint(0, N_tr, (args.batch,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        if step < args.steps - 300:
            t_j = t_base + (torch.rand(args.batch, n_s) - 0.5) * dt_j
        else:
            t_j = t_base.expand(args.batch, n_s)
        beta = 3.0 if step < 400 else (10.0 if step < 900 else 0.0)
        pred = render(m, ro, rd, t_j, dt_q, soft_beta=beta)
        loss = F.mse_loss(pred, gt)
        if args.l1 > 0:
            loss = loss + args.l1 * m.Q.abs().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            m.Q.clamp_(-w_max, w_max)

    vm, vmin, vmax = eval_model(m, imgs_t, poses_t, dirs_cam_t, va_idx, n_samples=n_s, dt_q=dt_q)
    print(f"[Cont] H={args.H} L={args.L} P={P} rgb={args.rgb_act} w0={args.w0_mul} wod={args.wo_div} div={args.div} wmax={w_max:.2f} | val={vm:.3f} dB ({vmin:.2f}..{vmax:.2f}) | {time.perf_counter()-t0:.1f}s")
    with torch.no_grad():
        print(f"  stds: b0={m.Q[0].std():.2f} W0={m.Q[1:4].std():.2f} bh={m.Q[4].std():.2f} Wh={m.Q[5:5+args.H].std():.2f} Wo={m.Q[5+args.H:].std():.2f}")

    # QAT with gentle lr!
    opt_q = torch.optim.Adam(m.parameters(), lr=args.qat_lr)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=args.qat_steps, eta_min=1e-4)
    t_fix = t_base.expand(args.batch, n_s)
    for step in range(args.qat_steps):
        idx = torch.randint(0, N_tr, (args.batch,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        Qq, _ = quant_lin_ste(m.Q, args.K, args.div)
        pred = render(m, ro, rd, t_fix, dt_q, soft_beta=0.0, Q_use=Qq)
        loss = F.mse_loss(pred, gt)
        if args.l1 > 0:
            loss = loss + args.l1 * m.Q.abs().mean()
        opt_q.zero_grad(); loss.backward(); opt_q.step(); sched_q.step()
        with torch.no_grad():
            m.Q.clamp_(-w_max, w_max)

    with torch.no_grad():
        S_r = np.round(m.S.numpy(), 2)
        m.S.copy_(torch.tensor(S_r))
        bo_r = None
        if args.use_bo:
            bo_r = np.round(m.bo.numpy(), 2)
            m.bo.copy_(torch.tensor(bo_r))
        _, q_idx = quant_lin_ste(m.Q, args.K, args.div)
        q_idx_np = q_idx.numpy().copy()
        if args.codec == "b92" and q_idx_np.reshape(-1)[-1] == 57:
            q_idx_np.reshape(-1)[-1] = 56
        half = (args.K - 1) / 2.0
        Q_exact = torch.tensor((q_idx_np.astype(np.float32) - half) / args.div)
        vmq, vminq, vmaxq = eval_model(m, imgs_t, poses_t, dirs_cam_t, va_idx, n_samples=n_s, dt_q=dt_q, Q_use=Q_exact)
    cnt = np.bincount(q_idx_np.reshape(-1), minlength=args.K).astype(float)
    pr = cnt[cnt > 0] / P
    H_ent = float(-(pr * np.log2(pr)).sum())
    print(f"[QAT ] K={args.K} div={args.div} H={H_ent:.2f} b/p S={S_r.tolist()} | val={vmq:.3f} dB ({vminq:.2f}..{vmaxq:.2f})")

    src = encode_single_matrix(q_idx_np, args.H, args.L, n_s, dt_q, S_r, K=args.K, div=args.div,
                               codec=args.codec, w0_mul=args.w0_mul, wo_div=args.wo_div,
                               rgb_act=args.rgb_act, bo_vec=bo_r)
    with open(args.out, "w", encoding="ascii") as fp:
        fp.write(src)
    print(f"Wrote {args.out}: {len(src)} bytes!")

    # Safe rANS comparison
    try:
        alt = encode_single_matrix(q_idx_np, args.H, args.L, n_s, dt_q, S_r, K=args.K, div=args.div,
                                   codec="rans95", w0_mul=args.w0_mul, wo_div=args.wo_div,
                                   rgb_act=args.rgb_act, bo_vec=bo_r)
        print(f"  (vs rans95: {len(alt)} B)")
        if len(alt) < len(src):
            ap_out = args.out.replace(".py", "_rans.py")
            with open(ap_out, "w", encoding="ascii") as fp:
                fp.write(alt)
            print(f"  SAVED SMALLER rANS: {ap_out} ({len(alt)} B!)")
    except Exception as e:
        print(f"  (rans95 skipped: {e})")

    ckpt_path = args.out.replace(".py", ".pt").replace("/submissions/", "/experiments/golf/")
    torch.save({"args": vars(args), "Q_idx": q_idx_np, "S": S_r, "bo": bo_r, "state": m.state_dict(), "val": vmq}, ckpt_path)

if __name__ == "__main__":
    main()
