"""Ultra-smol Round 2 direct-alpha TiedSIREN (NO skip, single sigmoid!) with /27-3 (-8 B!) + direct ASCII polish!
Code overhead: ~343 B!
  H=7 (116 B weights): ~459 B total!
  H=8 (140 B weights): ~483 B total!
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
    f = float(d["focal"])
    ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(ig - 50) / f, -(jg - 50) / f, -np.ones_like(ig)], -1).astype(np.float32)
    return torch.tensor(imgs), torch.tensor(poses), torch.tensor(dc)

def build_rays(imgs_t, poses_t, dc, idxs):
    os_l, ds_l, cs_l = [], [], []
    for k in idxs:
        p = poses_t[k]; rd = dc @ p[:3, :3].T
        os_l.append(p[:3, 3].expand(100, 100, 3).reshape(-1, 3))
        ds_l.append(rd.reshape(-1, 3))
        cs_l.append(imgs_t[k].reshape(-1, 3))
    return torch.cat(os_l), torch.cat(ds_l), torch.cat(cs_l)

class DirectAlphaTiedSIREN(nn.Module):
    def __init__(self, H=8, L=9, w0=5.0, w_min=-1.70, w_max=1.67):
        super().__init__()
        self.H = H; self.L = L; self.w_min = w_min; self.w_max = w_max
        # w: (H+9, H) -> [:3]=W0, [3]=b0, [4:4+H]=Wh, [4+H]=bh, [5+H:]=Wo.T
        # Plus b_out (4,) at end of flat array a
        P = (H + 9) * H + 4
        a = torch.zeros(P)
        w = a[:-4].view(H + 9, H)
        nn.init.uniform_(w[:3], -w0 / 3, w0 / 3)
        nn.init.uniform_(w[4:4+H], -math.sqrt(6 / H), math.sqrt(6 / H))
        nn.init.uniform_(w[5+H:], -math.sqrt(6 / H), math.sqrt(6 / H))
        a[-4:] = torch.tensor([1.0, 0.0, 0.0, 0.5])  # note z = 1/(1+exp(logit + b)) -> negative sign!
        self.a = nn.Parameter(a.clamp(w_min, w_max))
        self.S = nn.Parameter(torch.tensor([0.06, -0.05, 0.14]))

    def forward_render(self, ro, rd, t_vals, a_use=None):
        # t_vals: ordered FAR -> NEAR (5.4 -> 2.8)
        a = self.a if a_use is None else a_use
        H = self.H
        w = a[:-4].view(H + 9, H)
        b_out = a[-4:]
        x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_vals.unsqueeze(-1)
        x = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        h = torch.sin(x @ w[:3] + w[3])
        for _ in range(self.L - 1):
            h = torch.sin(h @ w[4:4+H] + w[4+H])
        z = torch.sigmoid(-(h @ w[5+H:].T + b_out))
        al = z[..., :1]
        col = z[..., 1:]
        # Reverse to near -> far for exact vectorized compositing
        al_r = torch.flip(al, dims=[-2])
        col_r = torch.flip(col, dims=[-2])
        T_end = torch.cumprod((1.0 - al_r).squeeze(-1), dim=-1)
        T_prev = torch.cat([torch.ones_like(T_end[..., :1]), T_end[..., :-1]], dim=-1)
        rgb = ((T_prev - T_end).unsqueeze(-1) * col_r).sum(dim=-2)
        return rgb * F.relu(1.0 + (ro * self.S).sum(dim=-1, keepdim=True))

def fmt_f(v, d=2):
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    if s.startswith("0."): s = s[1:]
    if s.startswith("-0."): s = "-" + s[2:]
    return s if s else "0"

def write_py(path, b_arr, H, L, n_s, div, off, S_r, t_expr="r_[5.4:2.8:28j]"):
    # b_arr in 35..126, avoid trailing '\' (92)
    b = b_arr.copy()
    if b[-1] == 92: b[-1] = 91
    lit = 'rb"' + bytes(int(v) for v in b).decode("ascii") + '"'
    S_str = ",".join(fmt_f(float(v), 2) for v in S_r)
    code = (
        f"from numpy import*\n"
        f"y,x=mgrid[-50:50,-50:50]\n"
        f"a=r_[*{lit}]/{div}-{off};w=a[:-4].reshape(-1,{H})\n"
        f"def r(p,f):\n"
        f" *R,t=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0\n"
        f" for s in {t_expr}:\n"
        f"  X=t+d*s;X.T[0]=abs(X.T[0]);h=sin(X@w[:3]+w[3])\n"
        f"  for _ in' '*{L-1}:h=sin(h@w[4:{4+H}]+w[{4+H}])\n"
        f"  z=1/(1+exp(h@w[{5+H}:].T+a[-4:]));o+=(z[:,:,1:]-o)*z[:,:,:1]\n"
        f" return o*(1+t@[{S_str}])"
    )
    open(path, "w", encoding="ascii").write(code)
    return len(code)

@torch.no_grad()
def eval_val(m, imgs_t, poses_t, dc, idxs, n_s=28, a_use=None):
    tv = torch.linspace(5.4, 2.8, n_s)
    ps = []
    for k in idxs:
        p = poses_t[k]; rd = dc @ p[:3, :3].T; o = p[:3, 3].expand(100, 100, 3)
        rgb = m.forward_render(o, rd, tv.expand(100, 100, n_s), a_use=a_use)
        ps.append(-10 * math.log10(max(F.mse_loss(rgb.clamp(0, 1), imgs_t[k]).item(), 1e-10)))
    return float(np.mean(ps)), float(np.min(ps)), float(np.max(ps))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--L", type=int, default=9)
    ap.add_argument("--div", type=int, default=27)
    ap.add_argument("--off", type=int, default=3)
    ap.add_argument("--steps", type=int, default=5500)
    ap.add_argument("--n-s", type=int, default=28)
    ap.add_argument("--t-expr", default="r_[5.4:2.8:28j]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--polish", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    imgs_t, poses_t, dc = load_data()
    tr_o, tr_d, tr_c = build_rays(imgs_t, poses_t, dc, list(range(100)))
    va_idx = list(range(90, 100))
    N_tr = tr_o.shape[0]

    w_min = 35.0 / args.div - args.off
    w_max = 126.0 / args.div - args.off
    m = DirectAlphaTiedSIREN(H=args.H, L=args.L, w_min=w_min, w_max=w_max)
    P = m.a.numel()
    t_base = torch.linspace(5.4, 2.8, args.n_s)
    dt_j = (5.4 - 2.8) / args.n_s
    opt = torch.optim.Adam(m.parameters(), lr=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-4)

    t0 = time.perf_counter()
    for step in range(args.steps):
        idx = torch.randint(0, N_tr, (2048,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        t_j = t_base + (torch.rand(2048, args.n_s) - 0.5) * dt_j if step < args.steps - 350 else t_base.expand(2048, args.n_s)
        pred = m.forward_render(ro, rd, t_j)
        loss = F.mse_loss(pred, gt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            m.a.clamp_(w_min, w_max)

    vm, vmin, vmax = eval_val(m, imgs_t, poses_t, dc, va_idx, n_s=args.n_s)
    print(f"[Cont] H={args.H} L={args.L} P={P} /{args.div}-{args.off} ({w_min:.2f}..{w_max:.2f}) | val={vm:.3f} dB ({vmin:.2f}..{vmax:.2f}) | {time.perf_counter()-t0:.1f}s")

    with torch.no_grad():
        S_r = np.round(m.S.numpy(), 2)
        m.S.copy_(torch.tensor(S_r))
        b_arr = torch.round((m.a + args.off) * args.div).clamp(35, 126).long().numpy()
        if b_arr[-1] == 92: b_arr[-1] = 91
        a_q = torch.tensor(b_arr.astype(np.float32) / args.div - args.off)
        vmq, vminq, vmaxq = eval_val(m, imgs_t, poses_t, dc, va_idx, n_s=args.n_s, a_use=a_q)
    print(f"[PTQ ] S={S_r.tolist()} | val={vmq:.3f} dB ({vminq:.2f}..{vmaxq:.2f}) (drop={vm-vmq:.3f} dB)")

    if args.polish > 0:
        # Polish directly on 25 diverse train_data.npz views (stride=4)
        v_cd = np.linspace(0, 99, 25, dtype=int).tolist()
        # Precompute Xs, cs, gts
        ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
        f_val = float(np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")["focal"])
        dc4 = torch.tensor(np.stack([(ig - 50) / f_val, -(jg - 50) / f_val, -np.ones_like(ig)], -1)[::4, ::4].astype(np.float32))
        ds4, cs4, gt4 = [], [], []
        for k in v_cd:
            p = poses_t[k]; ds4.append((dc4 @ p[:3, :3].T).reshape(-1, 3))
            cs4.append(p[:3, 3].expand(625, 3))
            gt4.append(imgs_t[k, ::4, ::4].reshape(-1, 3))
        ro4 = torch.stack(cs4, 0); rd4 = torch.stack(ds4, 0); gt4 = torch.stack(gt4, 0)
        tv4 = t_base.expand(len(v_cd), 625, args.n_s)
        @torch.no_grad()
        def cd_mse(ba):
            aq = torch.tensor(ba.astype(np.float32) / args.div - args.off)
            return float(F.mse_loss(m.forward_render(ro4, rd4, tv4, a_use=aq).clamp(0, 1), gt4).item())
        bm = cd_mse(b_arr)
        print(f"  Polish start: cd={-10*math.log10(bm):.3f} dB")
        tp = time.perf_counter()
        for pi in range(args.polish):
            ag = torch.tensor(b_arr.astype(np.float32) / args.div - args.off, requires_grad=True)
            loss = F.mse_loss(m.forward_render(ro4, rd4, tv4, a_use=ag).clamp(0, 1), gt4)
            loss.backward()
            gf = ag.grad.detach().numpy()
            order = np.argsort(-np.abs(gf))
            mv = 0
            for j in order:
                v0 = int(b_arr[j]); bv = v0
                sgn = -1 if gf[j] > 0 else 1
                for dv in (sgn, -sgn):
                    nv = v0 + dv
                    if nv < 35 or nv > 126 or (j == P - 1 and nv == 92): continue
                    b_arr[j] = nv
                    mn = cd_mse(b_arr)
                    if mn < bm - 1e-8:
                        bm = mn; bv = nv; break
                b_arr[j] = bv
                if bv != v0: mv += 1
            print(f"  Pass {pi+1}: cd={-10*math.log10(bm):.3f} dB | moves={mv} | {time.perf_counter()-tp:.1f}s")
            if mv == 0: break

    nb = write_py(args.out, b_arr, args.H, args.L, args.n_s, args.div, args.off, S_r, args.t_expr)
    print(f"Wrote {args.out}: {nb} bytes!")

if __name__ == "__main__":
    main()
