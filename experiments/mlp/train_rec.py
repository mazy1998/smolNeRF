#!/usr/bin/env python3
"""Zero-reshape Weight-Tied Recurrent SIREN (shared_w_nob) trainer, QAT, VQ, polish & exporter.
Trains strictly on data/train_data.npz (views 0..89 train, 90..99 val unless --use_all).
Supports:
  - wh_mode: full (H*H) | sym (H*(H+1)//2 symmetric Wh!) | lowrank (2*H*R)
  - quant: fp32 | q95 | q92 | q32 | q20 | q16 | q9 | q4 | vq2 | vq3
  - Zero-reshape stacked layout w = a[:-4].reshape(-1, H)
  - Exact X-mirror symmetry |x|, tight ray bounds [2.8, 5.4], directional sun shading
"""
import argparse
import math
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_nerf import load_data, precompute_rays, CAM_R
from train_qat_golf import make_vq_table, ste_quant_vec, psnr_stats
from pack_utils import encode_rb92, encode_rb95, fmt_float


def get_rec_param_count(H, wh_mode="full", R=4):
    # W0 (3,H) + b0 (H) + Wh + bh (H) + Wo.T (4,H) + bo (4)
    n_wh = H * H if wh_mode == "full" else (H * (H + 1) // 2 if wh_mode == "sym" else 2 * H * R)
    return 3 * H + H + n_wh + H + 4 * H + 4


def decode_sym_wh(v, H):
    """Unpack upper/lower triangle vector v of length H*(H+1)//2 into symmetric (H,H) matrix."""
    tril_i, tril_j = torch.tril_indices(H, H, device=v.device)
    M = torch.zeros(H, H, device=v.device, dtype=v.dtype)
    M[tril_i, tril_j] = v
    M[tril_j, tril_i] = v
    return M


def unpack_rec(a, H, wh_mode="full", R=4):
    i0 = 3 * H
    W0 = a[:i0].view(3, H)
    b0 = a[i0:i0 + H]
    idx = i0 + H
    if wh_mode == "full":
        Wh = a[idx:idx + H * H].view(H, H)
        idx += H * H
    elif wh_mode == "sym":
        n_sym = H * (H + 1) // 2
        Wh = decode_sym_wh(a[idx:idx + n_sym], H)
        idx += n_sym
    elif wh_mode == "lowrank":
        U = a[idx:idx + H * R].view(H, R)
        V = a[idx + H * R:idx + 2 * H * R].view(R, H)
        Wh = U @ V
        idx += 2 * H * R
    else:
        raise ValueError(wh_mode)
    bh = a[idx:idx + H]
    idx += H
    Wo_T = a[idx:idx + 4 * H].view(4, H)
    idx += 4 * H
    bo = a[idx:idx + 4]
    return W0, b0, Wh, bh, Wo_T, bo


def forward_rec(a, sun_w, pts, ro, H, L, wh_mode="full", R=4, sym="abs", sun="scalar"):
    x = torch.cat([pts[..., :1].abs(), pts[..., 1:]], -1) if sym == "abs" else pts
    W0, b0, Wh, bh, Wo_T, bo = unpack_rec(a, H, wh_mode, R)
    h = torch.sin(x @ W0 + b0)
    for _ in range(L - 1):
        h = torch.sin(h @ Wh + bh)
    o = h @ Wo_T.T + bo
    z = torch.sigmoid(o)
    alpha = z[..., 0]
    col = z[..., 1:]
    T = torch.cumprod(1.0 - alpha, -1)
    T_prev = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], -1)
    w = T_prev - T
    rgb = (w[..., None] * col).sum(-2)
    if sun == "scalar" and ro is not None:
        mod = 1.0 + (ro / CAM_R) @ sun_w
        rgb = rgb * mod[:, None]
    elif sun == "rgb" and ro is not None:
        mod = 1.0 + (ro / CAM_R) @ sun_w
        rgb = rgb * mod
    return rgb


def init_rec(H, L, w0=3.0, wh_mode="full", R=4, sym="abs", device="cpu"):
    BBOX_CTR = np.array([0.0, 0.0, 0.23], dtype=np.float32)
    BBOX_RAD = np.array([0.65, 1.12, 0.78], dtype=np.float32)
    W0 = np.random.uniform(-1 / 3, 1 / 3, (3, H)).astype(np.float32)
    b0 = np.zeros(H, dtype=np.float32)
    if sym == "abs":
        s = np.array([2.0 / BBOX_RAD[0], 1.0 / BBOX_RAD[1], 1.0 / BBOX_RAD[2]], dtype=np.float32)
        shift = np.array([-1.0, -BBOX_CTR[1] / BBOX_RAD[1], -BBOX_CTR[2] / BBOX_RAD[2]], dtype=np.float32)
    else:
        s = 1.0 / BBOX_RAD
        shift = -BBOX_CTR / BBOX_RAD
    W0_f = (W0 * s[:, None] * w0).reshape(-1)
    b0_f = ((b0 + shift @ W0) * w0).reshape(-1)
    c = math.sqrt(6.0 / H)
    if wh_mode == "full":
        wh_f = np.random.uniform(-c, c, (H, H)).astype(np.float32).reshape(-1)
    elif wh_mode == "sym":
        M = np.random.uniform(-c, c, (H, H)).astype(np.float32)
        M = (M + M.T) * 0.5
        ti, tj = np.tril_indices(H)
        wh_f = M[ti, tj]
    elif wh_mode == "lowrank":
        U = np.random.uniform(-math.sqrt(3 / H), math.sqrt(3 / H), (H, R)).astype(np.float32)
        V = np.random.uniform(-math.sqrt(6 / R), math.sqrt(6 / R), (R, H)).astype(np.float32)
        wh_f = np.concatenate([U.reshape(-1), V.reshape(-1)])
    bh_f = np.zeros(H, dtype=np.float32)
    co = math.sqrt(6.0 / H) / w0
    wo_f = np.random.uniform(-co, co, (4, H)).astype(np.float32).reshape(-1)
    bo_f = np.array([-2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return torch.from_numpy(np.concatenate([W0_f, b0_f, wh_f, bh_f, wo_f, bo_f])).to(device)


def render_eval(a_q, sun_w, ro, rd, args, chunk=2500):
    V = ro.shape[0]
    t = torch.linspace(args.near, args.far, args.N, device=ro.device)
    preds = []
    with torch.no_grad():
        for v in range(V):
            rd_v = rd[v].reshape(-1, 3)
            ro_v = ro[v]
            out_v = []
            for s in range(0, 10000, chunk):
                pts = ro_v + t[None, :, None] * rd_v[s:s + chunk, None, :]
                out_v.append(forward_rec(a_q, sun_w, pts, ro_v[None, :].expand(pts.shape[0], 3),
                                         args.H, args.L, args.wh_mode, args.R, args.sym, args.sun))
            preds.append(torch.cat(out_v, 0).reshape(100, 100, 3))
    return torch.stack(preds, 0)


def polish_discrete(codes, s_val, sun_w, tr_ro, tr_rd, tr_gt, args, E=None, passes=1):
    device = tr_ro.device
    P = get_rec_param_count(args.H, args.wh_mode, args.R)
    V = tr_gt.shape[0]
    g = torch.Generator(device="cpu").manual_seed(42)
    n_rays = min(4096, V * 100)
    v_idx = torch.randint(0, V, (n_rays,), generator=g)
    r_idx = torch.randint(0, 10000, (n_rays,), generator=g)
    ro_b = tr_ro[v_idx].to(device)
    rd_b = tr_rd.reshape(V, 10000, 3)[v_idx, r_idx].to(device)
    gt_b = tr_gt.reshape(V, 10000, 3)[v_idx, r_idx].to(device)
    t = torch.linspace(args.near, args.far, args.N, device=device)
    pts = ro_b[:, None, :] + t[None, :, None] * rd_b[:, None, :]

    def decode(c_vec):
        if args.quant.startswith("q"):
            Q = int(args.quant[1:])
            half = (Q - 1) / 2.0
            return (c_vec.float() - half) / half * s_val
        elif args.quant.startswith("vq"):
            return (E[c_vec] * s_val).reshape(-1)[:P]

    def loss_of(c_vec):
        with torch.no_grad():
            pred = forward_rec(decode(c_vec), sun_w, pts, ro_b, args.H, args.L, args.wh_mode, args.R, args.sym, args.sun)
            return float(F.mse_loss(pred.clamp(0, 1), gt_b))

    c = codes.clone()
    cur = loss_of(c)
    t0 = time.time()
    n_imp = 0
    if args.quant.startswith("q"):
        Q = int(args.quant[1:])
        deltas = (-1, 1) if Q >= 64 else (-1, 1, -2, 2)
        for _ in range(passes):
            for i in range(P):
                orig = int(c[i].item())
                best_v, best_l = orig, cur
                for d in deltas:
                    nv = orig + d
                    if 0 <= nv < Q:
                        c[i] = nv
                        l = loss_of(c)
                        if l < best_l:
                            best_l, best_v = l, nv
                c[i] = best_v
                if best_v != orig:
                    cur = best_l
                    n_imp += 1
    elif args.quant.startswith("vq"):
        C = E.shape[0]
        for _ in range(passes):
            for i in range(len(c)):
                orig = int(c[i].item())
                best_v, best_l = orig, cur
                for nv in range(C):
                    if nv == orig:
                        continue
                    c[i] = nv
                    l = loss_of(c)
                    if l < best_l:
                        best_l, best_v = l, nv
                c[i] = best_v
                if best_v != orig:
                    cur = best_l
                    n_imp += 1
    print(f"Polish ({passes}p): {n_imp} improvements, mse->{cur:.5f} ({time.time()-t0:.1f}s)", flush=True)
    return c


def build_rec_submission(codes, s_val, sun_w, args, vq_std=1.0):
    H, L, N, wh_mode, R = args.H, args.L, args.N, args.wh_mode, args.R
    near = fmt_float(args.near, 2)
    far = fmt_float(args.far, 2)
    P = get_rec_param_count(H, wh_mode, R)
    codes_np = codes.cpu().numpy().astype(np.int64)

    # Sun expression
    if args.sun == "scalar":
        sw = (sun_w.cpu().numpy() / CAM_R).tolist()
        sw_s = ",".join(fmt_float(x, 3) for x in sw)
        sun_expr = f"*(1+t@[{sw_s}])"
    else:
        sun_expr = ""

    # Negate RGB output weights & biases (keep sigma positive) when scalar-quantized
    can_flip = args.quant.startswith("q")
    if can_flip:
        Q = int(args.quant[1:])
        c_flip = codes_np.copy()
        n_wh = H * H if wh_mode == "full" else (H * (H + 1) // 2 if wh_mode == "sym" else 2 * H * R)
        i_wo = 3 * H + H + n_wh + H
        wo = c_flip[i_wo:i_wo + 4 * H].reshape(4, H)
        bo = c_flip[i_wo + 4 * H:i_wo + 4 * H + 4]
        wo[1:, :] = (Q - 1) - wo[1:, :]
        bo[1:] = (Q - 1) - bo[1:]
        codes_np = c_flip

    # Build unpacker
    if args.quant == "q95":
        # Safe nudge for triple quotes / trailing quote / trailing backslash
        if codes_np[-1] + 32 in (34, 92):
            codes_np[-1] = 56
        # Break any triple '"' run
        for j in range(len(codes_np) - 2):
            if codes_np[j] == 2 and codes_np[j+1] == 2 and codes_np[j+2] == 2:
                codes_np[j+1] = 3
        pay = encode_rb95(codes_np)
        step = s_val / 47.0
        unpack = f'a=(frombuffer(rb"""{pay}""","u1")-79.)*{fmt_float(step, 5)}'

    elif args.quant == "q92":
        if codes_np[-1] + 35 == 92:
            codes_np[-1] = 56
        pay = encode_rb92(codes_np)
        step = s_val / 45.5
        unpack = f'a=(frombuffer(rb"{pay}","u1")-80.5)*{fmt_float(step, 5)}'

    elif args.quant == "q9":
        pad = (2 - len(codes_np) % 2) % 2
        if pad:
            codes_np = np.concatenate([codes_np, np.zeros(pad, np.int64)])
        b = codes_np[0::2] * 9 + codes_np[1::2]
        if b[-1] + 35 == 92:
            b[-1] = 56
        pay = encode_rb92(b)
        step = s_val / 4.0
        unpack = f'b=frombuffer(rb"{pay}","u1")-35.;a=(c_[b//9,b%9].ravel()-4)*{fmt_float(step, 5)}'

    elif args.quant == "q20":
        pad = (3 - len(codes_np) % 3) % 3
        if pad:
            codes_np = np.concatenate([codes_np, np.zeros(pad, np.int64)])
        v = codes_np[0::3] * 400 + codes_np[1::3] * 20 + codes_np[2::3]
        b = np.empty(len(v) * 2, np.int64)
        b[0::2] = v // 92
        b[1::2] = v % 92
        if b[-1] + 35 == 92:
            b[-1] = 56
        pay = encode_rb92(b)
        step = s_val / 9.5
        unpack = f'b=frombuffer(rb"{pay}","u1")-35.;b=b[::2]*92+b[1::2];a=(c_[b//400,b//20%20,b%20].ravel()-9.5)*{fmt_float(step, 5)}'

    elif args.quant.startswith("q"):
        Q = int(args.quant[1:])
        n = 0
        for v in reversed(codes_np.tolist()):
            n = n * Q + int(v)
        while True:
            digits = []
            tmp = n
            while tmp > 0:
                tmp, r = divmod(tmp, 92)
                digits.append(r)
            digits.reverse()
            if digits and digits[-1] + 35 == 92:
                codes_np[-1] = max(0, codes_np[-1] - 1) if codes_np[-1] > 0 else 1
                n = 0
                for v in reversed(codes_np.tolist()):
                    n = n * Q + int(v)
            else:
                break
        pay = "".join(chr(d + 35) for d in digits)
        half = (Q - 1) / 2.0
        step = s_val / half
        if (Q & (Q - 1)) == 0:
            bits = Q.bit_length() - 1
            mask = Q - 1
            unpack = f'n=0\nfor c in rb"{pay}":n=n*92+c-35\na=(array([n>>i*{bits}&{mask} for i in range({P})])-{fmt_float(half, 1)})*{fmt_float(step, 5)}'
        else:
            unpack = f'n=0\nfor c in rb"{pay}":n=n*92+c-35\na=[]\nfor _ in[0]*{P}:a+=[n%{Q}];n//={Q}\na=(array(a)-{fmt_float(half, 1)})*{fmt_float(step, 5)}'

    elif args.quant.startswith("vq"):
        M = int(args.quant[2:])
        if codes_np[-1] + 35 == 92:
            codes_np[-1] = 56
        pay = encode_rb92(codes_np)
        scale_eff = s_val / vq_std
        c1 = ",".join(fmt_float(i ** 1.7, 3) for i in range(1, M + 1))
        c2 = ",".join(fmt_float(i * 2.3 + 1.0, 2) for i in range(1, M + 1))
        unpack = f'b=frombuffer(rb"{pay}","u1")[:,None]+0.;a=(sin(b*[{c1}])+sin(b*[{c2}])).ravel()*{fmt_float(scale_eff, 5)}'
    else:
        raise ValueError(args.quant)

    # Zero-reshape layer code!
    if wh_mode == "full":
        end_s = f"{P-4}" if args.quant in ("q9", "q20") or args.quant.startswith("vq") else "-4"
        setup = f"w=a[:{end_s}].reshape(-1,{H})"
        bo_s = f"a[{P-4}:{P}]" if args.quant in ("q9", "q20") or args.quant.startswith("vq") else "a[-4:]"
        layer_code = (
            f" h=sin(x@w[:3]+w[3])\n"
            f" for _ in[0]*{L-1}:h=sin(h@w[4:{4+H}]+w[{4+H}])\n"
            f" z=1/(1+exp({'-' if not can_flip else ''}(h@w[{5+H}:].T+{bo_s})))"
        )
        # Drop extra parens when can_flip
        if can_flip:
            layer_code = (
                f" h=sin(x@w[:3]+w[3])\n"
                f" for _ in[0]*{L-1}:h=sin(h@w[4:{4+H}]+w[{4+H}])\n"
                f" z=1/(1+exp(h@w[{5+H}:].T+{bo_s}))"
            )
    elif wh_mode == "sym":
        n_sym = H * (H + 1) // 2
        i_wh = 4 * H
        i_bh = i_wh + n_sym
        i_wo = i_bh + H
        i_bo = i_wo + 4 * H
        setup = (
            f"M=zeros(({H},{H}));I,J=tril_indices({H})\n"
            f"M[I,J]=M[J,I]=a[{i_wh}:{i_bh}]"
        )
        if can_flip:
            layer_code = (
                f" h=sin(x@a[:{3*H}].reshape(3,{H})+a[{3*H}:{i_wh}])\n"
                f" for _ in[0]*{L-1}:h=sin(h@M+a[{i_bh}:{i_wo}])\n"
                f" z=1/(1+exp(h@a[{i_wo}:{i_bo}].reshape(4,{H}).T+a[{i_bo}:{P}]))"
            )
        else:
            layer_code = (
                f" h=sin(x@a[:{3*H}].reshape(3,{H})+a[{3*H}:{i_wh}])\n"
                f" for _ in[0]*{L-1}:h=sin(h@M+a[{i_bh}:{i_wo}])\n"
                f" z=1/(1+exp(-(h@a[{i_wo}:{i_bo}].reshape(4,{H}).T+a[{i_bo}:{P}])))"
            )
    else:
        raise ValueError(wh_mode)

    if can_flip:
        out_line = f" return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}\n"
    else:
        out_line = f" return(-diff(cumprod(1-z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}\n"

    sym_line = " x[:,:,0]=abs(x[:,:,0])\n" if args.sym == "abs" else ""
    code = (
        f"from numpy import *\n"
        f"{unpack}\n"
        f"{setup}\n"
        f"def r(p,f):\n"
        f" m=100;k=arange(m*m);t=p[:3,3]\n"
        f" x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near}:{far}:{N}j][:,None]\n"
        f"{sym_line}"
        f"{layer_code}\n"
        f"{out_line}"
    )
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=int, default=12)
    p.add_argument("--L", type=int, default=5)
    p.add_argument("--wh_mode", default="full")
    p.add_argument("--R", type=int, default=4)
    p.add_argument("--w0", type=float, default=3.0)
    p.add_argument("--sym", default="abs")
    p.add_argument("--sun", default="scalar")
    p.add_argument("--near", type=float, default=2.8)
    p.add_argument("--far", type=float, default=5.4)
    p.add_argument("--N", type=int, default=24)
    p.add_argument("--quant", default="q92")
    p.add_argument("--vq_kind", default="sinsin")
    p.add_argument("--init_ckpt", default="")
    p.add_argument("--save", default="")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--qat_start", type=int, default=0)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--lr_s", type=float, default=1e-4)
    p.add_argument("--batch_rays", type=int, default=1024)
    p.add_argument("--polish", type=int, default=0)
    p.add_argument("--val_split", type=int, default=10)
    p.add_argument("--use_all", action="store_true")
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--emit", default="")
    p.add_argument("--run_eval", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    tr_imgs, tr_poses, va_imgs, va_poses, focal = load_data(args.val_split, args.use_all)
    tr_ro, tr_rd = precompute_rays(tr_poses, focal, device)
    va_ro, va_rd = precompute_rays(va_poses, focal, device)
    tr_gt = torch.from_numpy(tr_imgs).to(device)
    va_gt = torch.from_numpy(va_imgs).to(device)

    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        a_init = ck["a"].to(device)
        sw_init = ck["sun_w"].to(device)
    else:
        a_init = init_rec(args.H, args.L, args.w0, args.wh_mode, args.R, args.sym, device)
        sw_init = torch.tensor([0.21, -0.16, 0.30], device=device) if args.sun == "scalar" else torch.zeros(3, device=device)

    a = nn.Parameter(a_init.clone())
    sun_w = nn.Parameter(sw_init.clone())
    P = a.numel()

    E, vq_std = None, 1.0
    if args.quant.startswith("vq"):
        M = int(args.quant[2:])
        E, vq_std = make_vq_table(M, args.vq_kind, device=device)
        s_init = float(a.detach().std().clamp(min=0.3))
    elif args.quant.startswith("q"):
        s_init = float(a.detach().abs().max().clamp(min=0.5)) * 0.92
    else:
        s_init = 1.0
    s_param = nn.Parameter(torch.tensor(s_init, device=device))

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

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, M_rays, (B,), device=device)
        ro_b = ro_flat[idx]
        rd_b = rd_flat[idx]
        gt_b = gt_flat[idx]
        t_j = t_lin[None, :] + (torch.rand(B, args.N, device=device) - 0.5) * dt
        pts = ro_b[:, None, :] + t_j[:, :, None] * rd_b[:, None, :]

        use_q = args.quant != "fp32" and step >= args.qat_start
        if use_q:
            # Update s_init automatically when QAT kicks in after fp32 warmup
            if step == args.qat_start and args.qat_start > 0:
                with torch.no_grad():
                    if args.quant.startswith("vq"):
                        s_param.fill_(float(a.std().clamp(min=0.3)))
                    else:
                        s_param.fill_(float(a.abs().max().clamp(min=0.5)) * 0.92)
            a_q, _ = ste_quant_vec(a, s_param, args.quant, E)
        else:
            a_q = a

        pred = forward_rec(a_q, sun_w, pts, ro_b, args.H, args.L, args.wh_mode, args.R, args.sym, args.sun)
        loss = F.mse_loss(pred, gt_b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            with torch.no_grad():
                if args.quant != "fp32":
                    a_ev, c_ev = ste_quant_vec(a, s_param, args.quant, E)
                else:
                    a_ev, c_ev = a, None
                preds = render_eval(a_ev, sun_w, va_ro, va_rd, args)
                pm, pmin, pmax = psnr_stats(preds, va_gt)
                if (pm >= best_p) and (step >= args.qat_start or args.quant == "fp32"):
                    best_p = pm
                    best_pack = (pm, pmin, pmax, a.detach().clone(), c_ev.clone() if c_ev is not None else None,
                                 float(s_param.abs().item()), sun_w.detach().clone())
                if args.verbose:
                    print(f"step {step:5d}/{args.steps} | loss {loss.item():.5f} | s {float(s_param.abs()):.3f} | val {pm:.2f} (min {pmin:.2f}, max {pmax:.2f}) | {time.time()-t0:.1f}s", flush=True)

    pm, pmin, pmax, a_best, codes, s_val, sw_best = best_pack
    if args.save:
        torch.save({"a": a_best, "sun_w": sw_best, "args": vars(args), "val": pm}, args.save)

    if args.polish > 0 and codes is not None:
        codes = polish_discrete(codes, s_val, sw_best, tr_ro, tr_rd, tr_gt, args, E=E, passes=args.polish)
        with torch.no_grad():
            if args.quant.startswith("q"):
                Q = int(args.quant[1:])
                half = (Q - 1) / 2.0
                a_ev = (codes.float() - half) / half * s_val
            else:
                a_ev = (E[codes] * s_val).reshape(-1)[:P]
            preds = render_eval(a_ev, sw_best, va_ro, va_rd, args)
            pm, pmin, pmax = psnr_stats(preds, va_gt)

    print(f"DONE rec({args.wh_mode}) H={args.H} L={args.L} N={args.N} q={args.quant} P={P} s={s_val:.4f} val={pm:.3f} (min {pmin:.2f}, max {pmax:.2f}) time={time.time()-t0:.1f}s", flush=True)

    if args.emit and codes is not None:
        code_str = build_rec_submission(codes, s_val, sw_best, args, vq_std=vq_std)
        with open(args.emit, "w", encoding="ascii") as f:
            f.write(code_str)
        print(f"EMITTED {args.emit}: {len(code_str.encode('ascii'))} B", flush=True)
        if args.run_eval:
            subprocess.run(["/opt/anaconda3/bin/python", "eval.py", args.emit], check=False)


if __name__ == "__main__":
    main()
