"""Round 2 TiedSIREN trainer & QAT pipeline for sub-900B 22dB pure-NeRF.
STRICTLY trains on data/train_data.npz ONLY (never reads tiny_nerf_data.npz).
Row layout matches golfed template:
  q = [sig (1), rgb (3), b0 (1), W0 (3), bh (1), Wh (H)]  shape (H+9, H)
  where b in [35..126] (92 printable ASCII levels, avoiding trailing backslash 92).
"""
import argparse
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

DATA_PATH = "/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz"


def load_data():
    d = np.load(DATA_PATH)
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dirs_cam = np.stack(
        [(ig - 50) / focal, -(jg - 50) / focal, -np.ones_like(ig)], -1
    ).astype(np.float32)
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


def ste_quant(q, div, off):
    # q -> byte in [35..126] -> dequantized q, with STE gradient
    b = q * div + off * div  # exact inverse of b/div - off
    b_r = torch.clamp(torch.round(b), 35.0, 126.0)
    q_q = b_r / div - off
    return q + (q_q - q).detach()


def quant_bytes(q_np, div, off):
    b = np.clip(np.rint((q_np + off) * div), 35, 126).astype(np.int64)
    if b.reshape(-1)[-1] == 92:  # avoid trailing backslash in rb"..."
        b.reshape(-1)[-1] = 91 if ((q_np.reshape(-1)[-1] + off) * div < 92) else 93
    return b


def eval_mode_render(q, ro, rd, t_vals, S, H, L, mode="relu", w0_mul=2.0, s_div=12.0,
                     sig_mul=1.0, sig_add=0.0, rgb_mul=1.0, use_skip=True, soft_beta=0.0,
                     gain_clip=True, b_to_f_loop=False):
    # x: (..., N, 3)
    x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_vals.unsqueeze(-1)
    x_m = torch.cat([x[..., :1].abs(), x[..., 1:]], dim=-1)
    b0 = q[4]
    W0 = q[5:8]
    bh = q[8]
    Wh = q[9:]
    Wo = q[:4]  # [sig, rgb(negated)]
    g = torch.sin(x_m @ W0 * w0_mul + b0)
    h = g
    for _ in range(L):
        h = torch.sin(h @ Wh + bh + (g if use_skip else 0.0))
    u = h @ Wo.T  # (..., N, 4)
    u0 = u[..., 0]
    ur = u[..., 1:]

    if mode == "relu":
        if soft_beta > 0:
            s = F.softplus(u0, beta=soft_beta) / s_div
        else:
            s = F.relu(u0) / s_div
        c = torch.sigmoid(-ur * rgb_mul)
        Te = torch.exp(-torch.cumsum(s, dim=-1))
        Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
        w = Tp - Te
        rgb = (w.unsqueeze(-1) * c).sum(dim=-2)
    elif mode == "sig":
        # Exact match to back-to-front: o += (b - o) * a
        # with a = 1/(1+exp(u0*sig_mul+sig_add)), b = 1/(1+exp(ur*rgb_mul))
        # In front-to-back order: 1 - a = sigmoid(z), log(1-a) = -softplus(-z)
        z = u0 * sig_mul + sig_add
        a = torch.sigmoid(-z)
        c = torch.sigmoid(-ur * rgb_mul)
        if b_to_f_loop:
            o = torch.zeros_like(c[..., 0, :])
            for i in range(a.shape[-1] - 1, -1, -1):
                ai = a[..., i : i + 1]
                o = o + (c[..., i, :] - o) * ai
            rgb = o
        else:
            log_om = -F.softplus(-z)
            Te = torch.exp(torch.cumsum(log_om, dim=-1))
            Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
            rgb = ((Tp * a).unsqueeze(-1) * c).sum(dim=-2)
    elif mode == "tanh_sig":
        # 1-exp(-exp(u0)/s_div) or similar? No, skip
        raise ValueError(mode)
    else:
        raise ValueError(mode)

    gain = 1.0 + (ro * S).sum(dim=-1, keepdim=True)
    if gain_clip:
        gain = F.relu(gain)
    return rgb * gain


@torch.no_grad()
def eval_views(q, S, imgs_t, poses_t, dirs_cam_t, idxs, H, L, t_near, t_far, n_s, **kw):
    t_vals = torch.linspace(t_near, t_far, n_s)
    psnrs = []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        o = p[:3, 3].expand(100, 100, 3)
        rgb = eval_mode_render(q, o, rd, t_vals.expand(100, 100, n_s), S, H, L, soft_beta=0.0, **kw)
        mse = F.mse_loss(rgb.clamp(0.0, 1.0), imgs_t[k]).item()
        psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def init_q(H, w0_mul=2.0, wh_scale=1.0, mode="relu", seed=0, div=35.0, off=2.3, sig_add=0.0):
    g = torch.Generator().manual_seed(seed)
    q = torch.zeros(H + 9, H)
    # W0: range ~[-5/w0_mul, 5/w0_mul]
    w0_r = min(1.0, 4.5 / (3.0 * w0_mul))
    q[5:8].uniform_(-w0_r, w0_r, generator=g)
    # b0: small
    q[4].uniform_(-0.2, 0.2, generator=g)
    # Wh: sirén init scaled by wh_scale
    wh_r = math.sqrt(6.0 / H) * wh_scale
    q[9:].uniform_(-wh_r, wh_r, generator=g)
    # bh: zero
    q[8].zero_()
    # Wo: [sig, rgb(neg)]
    wo_r = math.sqrt(6.0 / H) * 0.8
    q[:4].uniform_(-wo_r, wo_r, generator=g)
    if mode == "sig" and sig_add == 0.0:
        # slightly bias initial alpha toward empty space?
        pass
    return q


def build_submission_code(b_flat, H, L, div, off, mode="relu", w0_mul=2.0, s_div=12.0,
                          sig_mul=1.0, sig_add=0.0, rgb_mul=1.0, t_near=2.8, t_far=5.3,
                          n_s=32, S_expr="[.06,-.04,.12]", use_skip=True):
    assert len(b_flat) == (H + 9) * H
    assert np.all((b_flat >= 35) & (b_flat <= 126))
    assert b_flat[-1] != 92
    lit = 'rb"' + bytes(int(v) for v in b_flat).decode("ascii") + '"'

    def fmt_num(v):
        if v == int(v):
            return str(int(v))
        s = f"{v:.4g}"
        if s.startswith("0."):
            s = s[1:]
        elif s.startswith("-0."):
            s = "-" + s[2:]
        return s

    div_s = fmt_num(div)
    off_s = fmt_num(off)
    w0_s = f"*{fmt_num(w0_mul)}" if w0_mul != 1.0 else ""
    skip_def = "h=g=" if use_skip else "h="
    skip_add = "+g" if use_skip else ""
    loop_str = f"for _ in' '*{L}:"

    if mode == "relu":
        sd_s = f"/{fmt_num(s_div)}" if s_div != 1.0 else ""
        rm_s = f"*{fmt_num(rgb_mul)}" if rgb_mul != 1.0 else ""
        out_line = f"a,*b=(h@q[:4].T).T;e=exp(-a.clip(0){sd_s});o=o*e+(1-e)/(1+exp(b{rm_s}))"
        if rgb_mul != 1.0:
            # b is a list of 3 arrays, multiplying list by scalar fails! Handle carefully
            out_line = f"a,*b=(h@q[:4].T).T;e=exp(-a.clip(0){sd_s});o=o*e+(1-e)/(1+exp(array(b){rm_s}))"
    elif mode == "sig":
        if sig_mul == 1.0 and sig_add == 0.0 and rgb_mul == 1.0:
            out_line = "a,*b=(1/(1+exp(h@q[:4].T))).T;o=o+(b-o)*a"
        elif sig_mul != 1.0 and sig_add == 0.0 and rgb_mul == 1.0:
            sm_s = fmt_num(sig_mul)
            out_line = f"a,*b=(1/(1+exp(h@q[:4].T*{sm_s}))).T;o=o+(b-o)*a"
        elif sig_mul == 1.0 and sig_add != 0.0 and rgb_mul == 1.0:
            sa_s = fmt_num(sig_add)
            out_line = f"a,*b=(h@q[:4].T).T;o+=(1/(1+exp(b))-o)/(1+exp(a+{sa_s}))"
        elif sig_mul != 1.0 and sig_add != 0.0 and rgb_mul == 1.0:
            sm_s = fmt_num(sig_mul)
            sa_s = fmt_num(sig_add)
            out_line = f"a,*b=(h@q[:4].T).T;o+=(1/(1+exp(b))-o)/(1+exp(a*{sm_s}+{sa_s}))"
        else:
            raise ValueError("Unsupported sig_mul/rgb_mul combo")
    else:
        raise ValueError(mode)

    o_init = "o=y*0" if (mode == "sig" and sig_add == 0.0) else "o=0"
    t_expr = f"r_[{fmt_num(t_far)}:{fmt_num(t_near)}:{n_s}j]"
    code = f"""from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*{lit}].reshape({H+9},{H})/{div_s}-{off_s}
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;{o_init}
 for t in {t_expr}:
  X=c+d*t;X.T[0]=abs(X.T[0]);{skip_def}sin(X@q[5:8]{w0_s}+q[4])
  {loop_str}h=sin(h@q[9:]+q[8]{skip_add})
  {out_line}
 return o.T*(1+c@{S_expr})"""
    return code


def train_one(args):
    imgs_t, poses_t, dirs_cam_t, focal = load_data()
    if args.full_train:
        tr_idxs = list(range(100))
        va_idxs = list(range(0, 100, 10))
    else:
        tr_idxs = list(range(90))
        va_idxs = list(range(90, 100))

    tr_o, tr_d, tr_c = build_rays(imgs_t, poses_t, dirs_cam_t, tr_idxs)
    N_tr = tr_o.shape[0]

    q = nn.Parameter(init_q(args.H, w0_mul=args.w0_mul, wh_scale=args.wh_scale,
                            mode=args.mode, seed=args.seed, div=args.div, off=args.off,
                            sig_add=args.sig_add))
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        q.data.copy_(ck["q_float"] if "q_float" in ck else ck["q"])
        S = nn.Parameter(ck["S"].clone()) if "S" in ck else nn.Parameter(torch.tensor([0.06, -0.04, 0.12]))
    else:
        S = nn.Parameter(torch.tensor([0.06, -0.04, 0.12]))

    if args.fix_S:
        S.requires_grad_(False)
        params = [q]
    else:
        params = [q, S]

    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr_min)

    t_base = torch.linspace(args.t_near, args.t_far, args.n_s)
    dt = (args.t_far - args.t_near) / args.n_s
    q_min = 35.0 / args.div - args.off
    q_max = 126.0 / args.div - args.off

    kw = dict(mode=args.mode, w0_mul=args.w0_mul, s_div=args.s_div,
              sig_mul=args.sig_mul, sig_add=args.sig_add, rgb_mul=args.rgb_mul,
              use_skip=not args.no_skip)

    best_q_val = -1.0
    best_q_state = None
    best_S = None
    t0 = time.perf_counter()

    qat_start = int(args.steps * args.qat_frac)
    for step in range(args.steps):
        idx = torch.randint(0, N_tr, (args.batch,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        if step < args.steps - max(250, args.steps // 10):
            t_j = t_base + (torch.rand(args.batch, args.n_s) - 0.5) * dt
        else:
            t_j = t_base.expand(args.batch, args.n_s)

        if args.mode == "relu":
            beta = 3.0 if step < args.steps * 0.12 else (10.0 if step < args.steps * 0.25 else 0.0)
        else:
            beta = 0.0

        use_qat = step >= qat_start
        q_eff = ste_quant(q, args.div, args.off) if use_qat else q
        pred = eval_mode_render(q_eff, ro, rd, t_j, S, args.H, args.L, soft_beta=beta, **kw)
        loss = F.mse_loss(pred, gt)

        # Gentle range penalty before QAT so weights stay inside [q_min, q_max]
        if not use_qat and args.range_pen > 0:
            over = F.relu(q - q_max).pow(2).sum() + F.relu(q_min - q).pow(2).sum()
            loss = loss + args.range_pen * over

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        if not use_qat:
            q.data.clamp_(q_min - 0.15, q_max + 0.15)
        sched.step()

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            q_np = q.detach().numpy()
            b_q = quant_bytes(q_np, args.div, args.off)
            q_dq = torch.tensor((b_q.astype(np.float32) / args.div - args.off))
            fm, _, _ = eval_views(q.detach(), S.detach(), imgs_t, poses_t, dirs_cam_t,
                                  va_idxs, args.H, args.L, args.t_near, args.t_far, args.n_s, **kw)
            qm, qmin, qmax = eval_views(q_dq, S.detach(), imgs_t, poses_t, dirs_cam_t,
                                        va_idxs, args.H, args.L, args.t_near, args.t_far, args.n_s, **kw)
            tag = "QAT" if use_qat else "FP "
            print(f"  [{step+1:4d}/{args.steps} {tag}] float={fm:5.2f} dB | quant={qm:5.2f} dB ({qmin:.2f}..{qmax:.2f}) | {time.perf_counter()-t0:5.1f}s", flush=True)
            if qm > best_q_val:
                best_q_val = qm
                best_q_state = b_q.copy()
                best_q_float = q.detach().clone()
                best_S = S.detach().clone()

    # Final eval
    code = None
    S_str = f"[{best_S[0].item():.4f},{best_S[1].item():.4f},{best_S[2].item():.4f}]"
    if args.S_expr:
        S_str = args.S_expr
    else:
        # Format compactly
        def fc(v):
            s = f"{v:.3f}".rstrip("0").rstrip(".")
            if s.startswith("0."): s = s[1:]
            elif s.startswith("-0."): s = "-" + s[2:]
            return s
        S_str = f"[{fc(best_S[0].item())},{fc(best_S[1].item())},{fc(best_S[2].item())}]"

    code = build_submission_code(
        best_q_state.reshape(-1), args.H, args.L, args.div, args.off,
        mode=args.mode, w0_mul=args.w0_mul, s_div=args.s_div,
        sig_mul=args.sig_mul, sig_add=args.sig_add, rgb_mul=args.rgb_mul,
        t_near=args.t_near, t_far=args.t_far, n_s=args.n_s,
        S_expr=S_str, use_skip=not args.no_skip
    )

    if args.save_ckpt:
        torch.save({
            "args": vars(args),
            "q_float": best_q_float,
            "b": best_q_state,
            "S": best_S,
            "S_expr": S_str,
            "val_q": best_q_val,
        }, args.save_ckpt)
    if args.out_sub:
        with open(args.out_sub, "w", encoding="ascii") as fp:
            fp.write(code)
    print(f"DONE {args.tag}: best_q={best_q_val:.3f} dB | bytes={len(code)} (w={(args.H+9)*args.H}, code={len(code)-(args.H+9)*args.H}) | S={S_str} | time={time.perf_counter()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--mode", choices=["relu", "sig"], default="relu")
    ap.add_argument("--div", type=float, default=35.0)
    ap.add_argument("--off", type=float, default=2.3)
    ap.add_argument("--w0-mul", type=float, default=2.0)
    ap.add_argument("--s-div", type=float, default=12.0)
    ap.add_argument("--sig-mul", type=float, default=1.0)
    ap.add_argument("--sig-add", type=float, default=0.0)
    ap.add_argument("--rgb-mul", type=float, default=1.0)
    ap.add_argument("--wh-scale", type=float, default=1.0)
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--t-near", type=float, default=2.8)
    ap.add_argument("--t-far", type=float, default=5.3)
    ap.add_argument("--n-s", type=int, default=32)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.2e-2)
    ap.add_argument("--lr-min", type=float, default=3e-4)
    ap.add_argument("--qat-frac", type=float, default=0.75)
    ap.add_argument("--range-pen", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-train", action="store_true")
    ap.add_argument("--fix-S", action="store_true")
    ap.add_argument("--S-expr", default="")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--out-sub", default="")
    args = ap.parse_args()
    train_one(args)


if __name__ == "__main__":
    main()
