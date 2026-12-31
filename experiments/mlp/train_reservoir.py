#!/usr/bin/env python3
"""Zero-Byte Reservoir TiedSIREN (Echo-State / ELM NeRF) explorer + QAT + ultra-golfed emitter!
Fixed chaotic matrix Wh = sin(arange(H*H).reshape(H,H)**2) * gain (0 learned bytes!).
Variants:
  - full  : learn W0(3,H), b0(H), bh(H), Wo(H,4), bo(4)  -> 9*H + 4 params
  - nob0  : learn W0(3,H), bh(H), Wo(H,4), bo(4)         -> 8*H + 4 params (b0=0)
  - elm   : fixed W0, b0; learn bh(H), Wo(H,4), bo(4)    -> 5*H + 4 params
  - head  : fixed W0, b0, bh; learn Wo(H,4), bo(4)       -> 4*H + 4 params
  - rff_head : fixed RFF input + fixed Wh; learn Wo, bo  -> 4*H + 4 params
  - mlp_elm  : fixed W0, b0, W1, b1; learn Wo, bo        -> 4*H + 4 params (non-recurrent!)
"""
import argparse
import math
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_nerf import load_data, precompute_rays, BBOX_CTR, BBOX_RAD, CAM_R
from train_qat_golf import ste_quant_vec, psnr_stats
from emit_rec_best import best_rational_sun
from pack_utils import encode_rb92, fmt_float


def make_fixed_mat(rows, cols, gain, seed_off=0, kind="sin_sq"):
    idx = np.arange(seed_off, seed_off + rows * cols, dtype=np.float64).reshape(rows, cols)
    if kind == "sin_sq":
        M = np.sin(idx * idx) * gain
    elif kind == "sin_lin":
        M = np.sin(idx * 1.6180339 + 0.5) * gain
    elif kind == "cos_sq":
        M = np.cos(idx * idx) * gain
    else:
        raise ValueError(kind)
    return torch.from_numpy(M.astype(np.float32))


def make_fixed_vec(n, gain, seed_off=0):
    idx = np.arange(seed_off, seed_off + n, dtype=np.float64)
    return torch.from_numpy((np.sin(idx * idx) * gain).astype(np.float32))


def get_gain_default(H):
    # sin(idx^2) has std = 1/sqrt(2) = 0.707; target SIREN/edge-of-chaos variance:
    # var(h @ Wh) = H * var(h) * (0.5 * g^2) ~ H * 0.5 * 0.5 * g^2 = H/4 * g^2
    # For std ~ 1.5 (rich sin nonlinearity without chaos): g ~ 3.0 / sqrt(H)
    return round(3.0 / math.sqrt(H), 2)


class ReservoirNeRF(nn.Module):
    def __init__(self, H=24, L=4, variant="full", gain=0.0, g0=2.5, kind="sin_sq",
                 sym="abs", sun="scalar", device="cpu", learn_gain=False):
        super().__init__()
        self.H = H
        self.L = L
        self.variant = variant
        self.kind = kind
        self.sym = sym
        self.sun = sun
        self.gain_val = gain if gain > 0 else get_gain_default(H)
        self.g0 = g0

        # Fixed reservoir hidden matrix (0 learned bytes!)
        Wh = make_fixed_mat(H, H, self.gain_val, 0, kind)
        self.register_buffer("Wh", Wh)
        if learn_gain:
            self.gain_p = nn.Parameter(torch.tensor(1.0))
        else:
            self.register_buffer("gain_p", torch.tensor(1.0))

        # Fixed W0 / b0 for elm/head variants
        if variant in ("elm", "head"):
            # Fold tight bbox + abs(x) scale into W0? Or just simple fixed W0 on raw x (cheaper code!)
            # Using raw x * g0 is 0 extra bytes and covers [-0.65,0.65]x[-1.1,1.1]x[-0.5,1.0]!
            self.register_buffer("W0_fix", make_fixed_mat(3, H, g0, H * H, kind))
            self.register_buffer("b0_fix", make_fixed_vec(H, 1.5, H * H + 3 * H))
        else:
            # Learned W0 (with tight bbox folded at init!)
            W0 = np.random.uniform(-1 / 3, 1 / 3, (3, H)).astype(np.float32)
            s = np.array([2.0 / BBOX_RAD[0], 1.0 / BBOX_RAD[1], 1.0 / BBOX_RAD[2]], dtype=np.float32) if sym == "abs" else 1.0 / BBOX_RAD
            shift = np.array([-1.0, -BBOX_CTR[1] / BBOX_RAD[1], -BBOX_CTR[2] / BBOX_RAD[2]], dtype=np.float32) if sym == "abs" else -BBOX_CTR / BBOX_RAD
            self.W0 = nn.Parameter(torch.from_numpy(W0 * s[:, None] * g0))
            if variant == "full":
                self.b0 = nn.Parameter(torch.from_numpy((shift @ W0) * g0))
            else:
                self.register_buffer("b0_fix", torch.zeros(H))

        if variant == "head":
            self.register_buffer("bh_fix", make_fixed_vec(H, 1.0, H * H + 4 * H))
        else:
            self.bh = nn.Parameter(torch.zeros(H))

        # Output linear head (Wo, bo)
        co = math.sqrt(6.0 / H) / 2.0
        self.Wo = nn.Parameter(torch.empty(4, H).uniform_(-co, co))
        self.bo = nn.Parameter(torch.tensor([-2.0, 0.0, 0.0, 0.0]))
        if sun == "scalar":
            self.sun_w = nn.Parameter(torch.tensor([0.21, -0.16, 0.30]))
        else:
            self.register_buffer("sun_w", torch.zeros(3))

    def get_flat_params(self):
        parts = []
        if self.variant == "full":
            parts += [self.W0.reshape(-1), self.b0, self.bh, self.Wo.reshape(-1), self.bo]
        elif self.variant == "nob0":
            parts += [self.W0.reshape(-1), self.bh, self.Wo.reshape(-1), self.bo]
        elif self.variant == "elm":
            parts += [self.bh, self.Wo.reshape(-1), self.bo]
        elif self.variant == "head":
            parts += [self.Wo.reshape(-1), self.bo]
        return torch.cat(parts, 0)

    def forward_vec(self, a, sun_w, pts, ro):
        H = self.H
        x = torch.cat([pts[..., :1].abs(), pts[..., 1:]], -1) if self.sym == "abs" else pts
        idx = 0
        if self.variant in ("full", "nob0"):
            W0 = a[idx:idx + 3 * H].view(3, H); idx += 3 * H
        else:
            W0 = self.W0_fix
        if self.variant == "full":
            b0 = a[idx:idx + H]; idx += H
        else:
            b0 = self.b0_fix
        if self.variant == "head":
            bh = self.bh_fix
        else:
            bh = a[idx:idx + H]; idx += H
        Wo = a[idx:idx + 4 * H].view(4, H); idx += 4 * H
        bo = a[idx:idx + 4]

        h = torch.sin(x @ W0 + b0)
        Wh = self.Wh * self.gain_p
        for _ in range(self.L - 1):
            h = torch.sin(h @ Wh + bh)
        z = torch.sigmoid(h @ Wo.T + bo)
        T = torch.cumprod(1.0 - z[..., 0], -1)
        T_prev = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], -1)
        rgb = ((T_prev - T)[..., None] * z[..., 1:]).sum(-2)
        if self.sun == "scalar" and ro is not None:
            rgb = rgb * (1.0 + (ro / CAM_R) @ sun_w)[:, None]
        return rgb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=int, default=24)
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--variant", default="full")
    p.add_argument("--gain", type=float, default=0.0)
    p.add_argument("--g0", type=float, default=2.5)
    p.add_argument("--kind", default="sin_sq")
    p.add_argument("--sym", default="abs")
    p.add_argument("--sun", default="scalar")
    p.add_argument("--near", type=float, default=2.8)
    p.add_argument("--far", type=float, default=5.4)
    p.add_argument("--N", type=int, default=28)
    p.add_argument("--quant", default="fp32")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--qat_start", type=int, default=3500)
    p.add_argument("--lr", type=float, default=6e-3)
    p.add_argument("--lr_s", type=float, default=1e-4)
    p.add_argument("--batch_rays", type=int, default=1024)
    p.add_argument("--val_split", type=int, default=10)
    p.add_argument("--use_all", action="store_true")
    p.add_argument("--eval_every", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default="")
    p.add_argument("--emit", default="")
    p.add_argument("--run_eval", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    tr_imgs, tr_poses, va_imgs, va_poses, focal = load_data(args.val_split, args.use_all)
    tr_ro, tr_rd = precompute_rays(tr_poses, focal, device)
    va_ro, va_rd = precompute_rays(va_poses, focal, device)
    tr_gt = torch.from_numpy(tr_imgs).to(device)
    va_gt = torch.from_numpy(va_imgs).to(device)

    m = ReservoirNeRF(args.H, args.L, args.variant, args.gain, args.g0, args.kind, args.sym, args.sun, device)
    a = nn.Parameter(m.get_flat_params().detach().clone())
    sun_w = nn.Parameter(m.sun_w.detach().clone())
    s_param = nn.Parameter(torch.tensor(2.0, device=device))
    P = a.numel()

    opt = torch.optim.Adam([
        {"params": [a], "lr": args.lr},
        {"params": [sun_w], "lr": args.lr * 0.3},
        {"params": [s_param], "lr": args.lr_s},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    V = tr_gt.shape[0]
    B = args.batch_rays
    ro_flat = tr_ro[:, None, None, :].expand(V, 100, 100, 3).reshape(-1, 3)
    rd_flat = tr_rd.reshape(-1, 3)
    gt_flat = tr_gt.reshape(-1, 3)
    M_rays = ro_flat.shape[0]
    t_lin = torch.linspace(args.near, args.far, args.N, device=device)
    dt = (args.far - args.near) / (args.N - 1)

    best_p = -1.0
    best_pack = None
    t0 = time.time()

    def eval_va(a_ev, sw_ev):
        preds = []
        with torch.no_grad():
            for v in range(va_ro.shape[0]):
                rd_v = va_rd[v].reshape(-1, 3)
                ro_v = va_ro[v]
                outs = []
                for s in range(0, 10000, 2500):
                    pts = ro_v + t_lin[None, :, None] * rd_v[s:s+2500, None, :]
                    outs.append(m.forward_vec(a_ev, sw_ev, pts, ro_v[None, :].expand(pts.shape[0], 3)))
                preds.append(torch.cat(outs, 0).reshape(100, 100, 3))
        return psnr_stats(torch.stack(preds, 0), va_gt)

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, M_rays, (B,), device=device)
        ro_b = ro_flat[idx]; rd_b = rd_flat[idx]; gt_b = gt_flat[idx]
        t_j = t_lin[None, :] + (torch.rand(B, args.N, device=device) - 0.5) * dt
        pts = ro_b[:, None, :] + t_j[:, :, None] * rd_b[:, None, :]

        if args.quant != "fp32" and step >= args.qat_start:
            if step == args.qat_start:
                with torch.no_grad():
                    s_param.fill_(float(a.abs().max().clamp(min=0.6)) * 0.90)
            a_q, _ = ste_quant_vec(a, s_param, args.quant, None)
        else:
            a_q = a
        pred = m.forward_vec(a_q, sun_w, pts, ro_b)
        loss = F.mse_loss(pred, gt_b)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            with torch.no_grad():
                if args.quant != "fp32" and step >= args.qat_start:
                    a_ev, c_ev = ste_quant_vec(a, s_param, args.quant, None)
                else:
                    a_ev, c_ev = a, None
                pm, pmin, pmax = eval_va(a_ev, sun_w)
                if pm >= best_p and (step >= args.qat_start or args.quant == "fp32"):
                    best_p = pm
                    best_pack = (pm, pmin, pmax, a.detach().clone(), c_ev.clone() if c_ev is not None else None,
                                 float(s_param.abs().item()), sun_w.detach().clone())
                if args.verbose:
                    print(f"  step {step:5d}/{args.steps} | loss {loss.item():.5f} | val {pm:.2f} (min {pmin:.2f}, max {pmax:.2f}) | {time.time()-t0:.1f}s", flush=True)

    pm, pmin, pmax, a_b, codes_b, s_val, sw_b = best_pack
    print(f"DONE res({args.variant}) H={args.H} L={args.L} g={m.gain_val} q={args.quant} P={P} val={pm:.3f} (min {pmin:.2f}, max {pmax:.2f}) time={time.time()-t0:.1f}s", flush=True)
    if args.save:
        torch.save({"a": a_b, "codes": codes_b, "s_val": s_val, "sun_w": sw_b, "args": vars(args), "gain": m.gain_val, "val": pm}, args.save)

    if args.emit and codes_b is not None:
        emit_res(codes_b.numpy(), s_val, sw_b.numpy(), args, m.gain_val)


def emit_res(codes_np, s_val, sun_w, args, gain):
    H, L, N, var = args.H, args.L, args.N, args.variant
    P = len(codes_np)
    near_s = fmt_float(args.near, 2)
    far_s = fmt_float(args.far, 2)
    g_s = fmt_float(gain, 2)
    sun_expr = best_rational_sun(sun_w) if args.sun == "scalar" else ""
    Q = int(args.quant[1:])
    codes_np = codes_np.copy()
    # Flip RGB output head signs so z=1/(1+exp(o)) gives 1-alpha and rgb directly!
    i_wo = P - 4 - 4 * H
    wo = codes_np[i_wo:i_wo + 4 * H].reshape(4, H)
    bo = codes_np[i_wo + 4 * H:P]
    wo[1:, :] = (Q - 1) - wo[1:, :]
    bo[1:] = (Q - 1) - bo[1:]

    if args.quant == "q92":
        if codes_np[-1] + 35 == 92: codes_np[-1] = 56
        pay = encode_rb92(codes_np)
        unpack = f'a=(frombuffer(rb"{pay}","B")-80.5)*{fmt_float(s_val/45.5, 4)}'
    elif args.quant == "q32":
        n = 0
        for v in reversed(codes_np.tolist()): n = n * 32 + int(v)
        digits = []
        tmp = n
        while tmp > 0: tmp, r = divmod(tmp, 92); digits.append(r)
        digits.reverse()
        if digits and digits[-1] + 35 == 92:
            codes_np[-1] = 1 if codes_np[-1] == 0 else codes_np[-1] - 1
            n = 0
            for v in reversed(codes_np.tolist()): n = n * 32 + int(v)
            digits = []
            tmp = n
            while tmp > 0: tmp, r = divmod(tmp, 92); digits.append(r)
            digits.reverse()
        pay = "".join(chr(d + 35) for d in digits)
        unpack = f'n=0\nfor c in rb"{pay}":n=n*92+c-35\na=(array([n>>i*5&31 for i in range({P})])-15.5)*{fmt_float(s_val/15.5, 4)}'
    elif args.quant == "q16":
        n = 0
        for v in reversed(codes_np.tolist()): n = n * 16 + int(v)
        digits = []
        tmp = n
        while tmp > 0: tmp, r = divmod(tmp, 92); digits.append(r)
        digits.reverse()
        pay = "".join(chr(d + 35) for d in digits)
        unpack = f'n=0\nfor c in rb"{pay}":n=n*92+c-35\na=(array([n>>i*4&15 for i in range({P})])-7.5)*{fmt_float(s_val/7.5, 4)}'
    elif args.quant == "q9":
        pad = (2 - len(codes_np) % 2) % 2
        if pad: codes_np = np.concatenate([codes_np, np.zeros(pad, np.int64)])
        b = codes_np[0::2] * 9 + codes_np[1::2]
        if b[-1] + 35 == 92: b[-1] = 56
        pay = encode_rb92(b)
        unpack = f'b=frombuffer(rb"{pay}","B")-35.;a=(c_[b//9,b%9].ravel()-4)*{fmt_float(s_val/4.0, 4)}'
    else:
        raise ValueError(args.quant)

    end_s = f"{P-4}" if args.quant == "q9" else "-4"
    bo_s = f"a[{P-4}:{P}]" if args.quant == "q9" else "a[-4:]"
    sep = "\n" if args.quant in ("q32", "q16") else ";"

    # Zero-byte Wh!
    hh = H * H
    if var == "full":
        # W0(3,H), b0(H), bh(H), Wo.T(4,H), bo(4)
        code = (
            f"from numpy import *{sep}{unpack};w=a[:{end_s}].reshape(-1,{H});W=sin(arange({hh}).reshape({H},{H})**2)*{g_s}\n"
            f"def r(p,f):\n"
            f" m=100;k=arange(m*m);t=p[:3,3];x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near_s}:{far_s}:{N}j][:,None];x.T[0]=abs(x.T[0]);h=sin(x@w[:3]+w[3])\n"
            f" for _ in[0]*{L-1}:h=sin(h@W+w[4])\n"
            f" z=1/(1+exp(h@w[5:].T+{bo_s}));return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}"
        )
    elif var == "nob0":
        code = (
            f"from numpy import *{sep}{unpack};w=a[:{end_s}].reshape(-1,{H});W=sin(arange({hh}).reshape({H},{H})**2)*{g_s}\n"
            f"def r(p,f):\n"
            f" m=100;k=arange(m*m);t=p[:3,3];x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near_s}:{far_s}:{N}j][:,None];x.T[0]=abs(x.T[0]);h=sin(x@w[:3])\n"
            f" for _ in[0]*{L-1}:h=sin(h@W+w[3])\n"
            f" z=1/(1+exp(h@w[4:].T+{bo_s}));return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}"
        )
    elif var == "elm":
        # Fixed W0, b0, Wh! Learn bh, Wo.T, bo -> 5*H + 4 params!
        code = (
            f"from numpy import *{sep}{unpack};w=a[:{end_s}].reshape(-1,{H});u=lambda s,o=0:sin((arange(s)+o)**2)\n"
            f"def r(p,f):\n"
            f" m=100;k=arange(m*m);t=p[:3,3];x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near_s}:{far_s}:{N}j][:,None];x.T[0]=abs(x.T[0]);h=sin(x@u({3*H},{hh}).reshape(3,{H})*{fmt_float(args.g0,2)}+u({H},{hh+3*H})*1.5)\n"
            f" for _ in[0]*{L-1}:h=sin(h@u({hh}).reshape({H},{H})*{g_s}+w[0])\n"
            f" z=1/(1+exp(h@w[1:].T+{bo_s}));return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}"
        )
    elif var == "head":
        code = (
            f"from numpy import *{sep}{unpack};w=a[:{end_s}].reshape(-1,{H});u=lambda s,o=0:sin((arange(s)+o)**2)\n"
            f"def r(p,f):\n"
            f" m=100;k=arange(m*m);t=p[:3,3];x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near_s}:{far_s}:{N}j][:,None];x.T[0]=abs(x.T[0]);h=sin(x@u({3*H},{hh}).reshape(3,{H})*{fmt_float(args.g0,2)}+u({H},{hh+3*H})*1.5)\n"
            f" for _ in[0]*{L-1}:h=sin(h@u({hh}).reshape({H},{H})*{g_s}+u({H},{hh+4*H}))\n"
            f" z=1/(1+exp(h@w.T+{bo_s}));return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}"
        )
    else:
        raise ValueError(var)

    with open(args.emit, "w", encoding="ascii") as f:
        f.write(code)
    print(f"EMITTED {args.emit}: {len(code.encode('ascii'))} B (H={H}, L={L}, var={var}, q={args.quant}, P={P})", flush=True)
    if args.run_eval:
        subprocess.run(["/opt/anaconda3/bin/python", "eval.py", args.emit], check=False)


if __name__ == "__main__":
    main()
