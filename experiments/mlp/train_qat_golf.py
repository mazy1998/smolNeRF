#!/usr/bin/env python3
"""End-to-end folded-SIREN QAT + 1-to-M hash-VQ + discrete polish + ultra-golfed exporter.
Trains strictly on data/train_data.npz (views 0..89 train, 90..99 val unless --use_all).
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
from pack_utils import encode_rb92, encode_bigint, fmt_float


def make_vq_table(M, kind="sinsin", start=35, base=92, device="cpu"):
    b = np.arange(start, start + base, dtype=np.float64)[:, None]
    k = np.arange(1, M + 1, dtype=np.float64)[None, :]
    if kind == "sinsin":
        # 13.73 dB SNR at M=2, 9.50 dB at M=3, 6.90 dB at M=4!
        # Short NumPy expr: sin(b[:,None]*[1,2.7])+sin(b[:,None]*[3.3,5.6]) or formula
        E = np.sin(b * (k ** 1.7)) + np.sin(b * (k * 2.3 + 1.0))
    elif kind == "sinpow":
        E = np.sin(b ** k)
    elif kind == "sincos":
        # Even shorter: sin(b*k)+cos(b*k*2.3) -> note c=cos, s=sin!
        E = np.sin(b * k) + np.cos(b * (k * 2.3))
    elif kind == "sin2":
        # Super short: sin(b[:,None]*c_[...])+cos(b[:,None]*...)
        c1 = k * 1.7
        c2 = k * 2.9 + 1.0
        E = np.sin(b * c1) + np.cos(b * c2)
    else:
        raise ValueError(kind)
    std = float(E.std())
    E = E / std
    return torch.from_numpy(E.astype(np.float32)).to(device), std


def get_param_count(H, L, arch="mlp"):
    if arch == "mlp":
        return (3 * H + H) + (L - 1) * (H * H + H) + (H * 4 + 4)
    elif arch == "shared_w_nob":
        return (3 * H + H) + (H * H + H) + (H * 4 + 4)
    else:
        raise ValueError(arch)


def forward_folded(a, sun_w, pts, ro, H, L, arch="mlp", sym="abs", sun="scalar"):
    """Exact match to exported NumPy renderer (with w0 & bbox norm folded into `a`).
    pts: (B, N, 3), ro: (B, 3) or None
    """
    x = pts
    if sym == "abs":
        x = torch.cat([x[..., :1].abs(), x[..., 1:]], -1)

    i0 = 3 * H + H
    w0 = a[:3 * H].view(3, H)
    b0 = a[3 * H:i0]
    h = torch.sin(x @ w0 + b0)

    hh = H * H
    st = hh + H
    if arch == "mlp":
        idx = i0
        for _ in range(L - 1):
            wi = a[idx:idx + hh].view(H, H)
            bi = a[idx + hh:idx + st]
            h = torch.sin(h @ wi + bi)
            idx += st
    elif arch == "shared_w_nob":
        wh = a[i0:i0 + hh].view(H, H)
        bh = a[i0 + hh:i0 + st]
        for _ in range(L - 1):
            h = torch.sin(h @ wh + bh)
        idx = i0 + st
    else:
        raise ValueError(arch)

    wo = a[idx:idx + H * 4].view(H, 4)
    bo = a[idx + H * 4:idx + H * 4 + 4]
    # Note: runtime computes z = 1/(1+exp(o)), where o[:,:,0] is +raw_s (-> 1-alpha)
    # and o[:,:,1:] is -raw_c (-> rgb). Here during training we use standard sign:
    o = h @ wo + bo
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


def init_folded_params(H, L, arch="mlp", w0=3.0, sym="abs", device="cpu"):
    # Initialize matching SIREN with folded bbox norm
    BBOX_CTR = np.array([0.0, 0.0, 0.23], dtype=np.float32)
    BBOX_RAD = np.array([0.65, 1.12, 0.78], dtype=np.float32)
    parts = []
    # L0
    W0 = np.random.uniform(-1/3, 1/3, (3, H)).astype(np.float32)
    b0 = np.zeros(H, dtype=np.float32)
    if sym == "abs":
        s = np.array([2.0 / BBOX_RAD[0], 1.0 / BBOX_RAD[1], 1.0 / BBOX_RAD[2]], dtype=np.float32)
        shift = np.array([-1.0, -BBOX_CTR[1] / BBOX_RAD[1], -BBOX_CTR[2] / BBOX_RAD[2]], dtype=np.float32)
    else:
        s = 1.0 / BBOX_RAD
        shift = -BBOX_CTR / BBOX_RAD
    parts.append((W0 * s[:, None] * w0).reshape(-1))
    parts.append(((b0 + shift @ W0) * w0).reshape(-1))
    # Hidden layers
    c = math.sqrt(6.0 / H)
    n_h = (L - 1) if arch == "mlp" else 1
    for _ in range(n_h):
        parts.append(np.random.uniform(-c, c, (H, H)).astype(np.float32).reshape(-1))
        parts.append(np.zeros(H, dtype=np.float32))
    # Out
    co = math.sqrt(6.0 / H) / w0
    parts.append(np.random.uniform(-co, co, (H, 4)).astype(np.float32).reshape(-1))
    bo = np.zeros(4, dtype=np.float32)
    bo[0] = -2.0
    parts.append(bo)
    return torch.from_numpy(np.concatenate(parts, 0)).to(device)


def init_from_ckpt(ckpt_path, device="cpu"):
    from golf_export import extract_folded_mlp, pack_flat_params
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = extract_folded_mlp(ck)
    flat, _ = pack_flat_params(m)
    a = torch.from_numpy(flat.astype(np.float32)).to(device)
    sw = torch.from_numpy(m["sun_w"].astype(np.float32)).to(device) if m["sun_w"] is not None else torch.zeros(3, device=device)
    return a, sw, m


def ste_quant_vec(a, s, mode, E=None, per_layer_slices=None):
    """Apply exact deployable quantization to vector `a` with straight-through gradient.
    CRITICAL: keep `s_pos` OUTSIDE `.detach()` so the scale parameter gets exact gradients!
    """
    if mode == "fp32":
        return a, None
    s_pos = s.abs().clamp(min=0.25)
    u = a / s_pos
    if mode.startswith("q"):
        Q = int(mode[1:])
        half = (Q - 1) / 2.0
        if Q % 2 == 1:
            q_int = torch.clamp(torch.round(u * half), -half, half)
            codes = (q_int + half).long()
            uq = q_int / half
        else:
            q_h = torch.clamp(torch.round(u * half - 0.5) + 0.5, -half, half)
            codes = torch.round(q_h + half).long()
            uq = q_h / half
        # STE on u, EXACT gradient on s_pos!
        uq_ste = u + (uq - u).detach()
        return uq_ste * s_pos, codes
    elif mode.startswith("vq"):
        C, M = E.shape
        n = a.numel()
        pad = (M - (n % M)) % M
        up = F.pad(u, (0, pad)) if pad else u
        G = up.view(-1, M)
        with torch.no_grad():
            d = torch.cdist(G, E)
            idx = d.argmin(-1)
        uq = E[idx].reshape(-1)[:n]
        # STE on u, EXACT gradient on s_pos!
        uq_ste = u + (uq - u).detach()
        return uq_ste * s_pos, idx
    else:
        raise ValueError(mode)


def render_eval(a_q, sun_w, ro, rd, near, far, N, H, L, arch, sym, sun, chunk=2500):
    V = ro.shape[0]
    t = torch.linspace(near, far, N, device=ro.device)
    preds = []
    with torch.no_grad():
        for v in range(V):
            rd_v = rd[v].reshape(-1, 3)
            ro_v = ro[v]
            out_v = []
            for s in range(0, 10000, chunk):
                pts = ro_v + t[None, :, None] * rd_v[s:s + chunk, None, :]
                out_v.append(forward_folded(a_q, sun_w, pts, ro_v[None, :].expand(pts.shape[0], 3), H, L, arch, sym, sun))
            preds.append(torch.cat(out_v, 0).reshape(100, 100, 3))
    return torch.stack(preds, 0)


def psnr_stats(preds, gt):
    pc = preds.clamp(0.0, 1.0)
    mse = ((pc - gt) ** 2).mean(dim=(1, 2, 3))
    p = -10.0 * torch.log10(mse.clamp(min=1e-10))
    return float(p.mean()), float(p.min()), float(p.max())


def polish_discrete(codes, s_val, sun_w, tr_ro, tr_rd, tr_gt, args, E=None, passes=2):
    """Fast greedy coordinate descent on discrete codes directly against training MSE."""
    device = tr_ro.device
    P = get_param_count(args.H, args.L, args.arch)
    # Sample a fixed diverse subset of 4096 training rays (balanced across views)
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
            pred = forward_folded(decode(c_vec), sun_w, pts, ro_b, args.H, args.L, args.arch, args.sym, args.sun)
            return float(F.mse_loss(pred.clamp(0, 1), gt_b))

    c = codes.clone()
    cur = loss_of(c)
    t0 = time.time()
    n_imp = 0
    if args.quant.startswith("q"):
        Q = int(args.quant[1:])
        for _ in range(passes):
            for i in range(P):
                orig = int(c[i].item())
                best_v, best_l = orig, cur
                for d in (-1, 1, -2, 2):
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
        n_b = len(c)
        for p_idx in range(passes):
            for i in range(n_b):
                orig = int(c[i].item())
                best_v, best_l = orig, cur
                # Try all 92 codes!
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
    print(f"Polish ({passes} passes): {n_imp} improvements, mse->{cur:.5f} ({time.time()-t0:.1f}s)", flush=True)
    return c


def build_submission(codes, s_val, sun_w, args, vq_std=1.0):
    """Emit ultra-golfed printable-ASCII Python+NumPy submission."""
    H, L, arch, N = args.H, args.L, args.arch, args.N
    near = fmt_float(args.near, 2)
    far = fmt_float(args.far, 2)
    P = get_param_count(H, L, arch)
    codes_np = codes.cpu().numpy().astype(np.int64)

    # Sun expression using t = p[:3,3]
    if args.sun == "scalar":
        sw = (sun_w.cpu().numpy() / CAM_R).tolist()
        sw_s = ",".join(fmt_float(x, 3) for x in sw)
        sun_expr = f"*(1+t@[{sw_s}])"
    else:
        sun_expr = ""

    # Negate output layer rgb weights/biases (keep sigma POSITIVE) so z=1/(1+exp(o)) gives:
    #   z[:,:,0] = 1 - alpha
    #   z[:,:,1:] = rgb
    # Wait: for quantized codes we need to apply negation carefully!
    # Since codes are symmetric around (Q-1)/2, flipping a code is literally c -> (Q-1)-c!
    # For VQ, we can't flip individual coords inside a group, so keep `-(...)` and `1-` for VQ!
    can_flip = args.quant.startswith("q")
    if can_flip:
        Q = int(args.quant[1:])
        c_flip = codes_np.copy()
        # Output layer starts at:
        i_out = (3 * H + H) + ((L - 1) if arch == "mlp" else 1) * (H * H + H)
        wo_slice = c_flip[i_out:i_out + H * 4].reshape(H, 4)
        bo_slice = c_flip[i_out + H * 4:i_out + H * 4 + 4]
        wo_slice[:, 1:] = (Q - 1) - wo_slice[:, 1:]
        bo_slice[1:] = (Q - 1) - bo_slice[1:]
        codes_np = c_flip

    # Build payload + unpacker
    if args.quant == "q92":
        if codes_np[-1] + 35 == 92:
            codes_np[-1] = 56
        pay = encode_rb92(codes_np)
        step = s_val / 45.5
        unpack = f'a=(frombuffer(rb"{pay}","u1")-80.5)*{fmt_float(step, 5)}'

    elif args.quant == "q9":
        # 2 params per byte: 9*9=81 <= 92
        pad = (2 - len(codes_np) % 2) % 2
        if pad:
            codes_np = np.concatenate([codes_np, np.zeros(pad, np.int64)])
        b = codes_np[0::2] * 9 + codes_np[1::2]
        if b[-1] + 35 == 92:
            b[-1] = 56
        pay = encode_rb92(b)
        step = s_val / 4.0
        unpack = (
            f'b=frombuffer(rb"{pay}","u1")-35.\n'
            f'a=(c_[b//9,b%9].ravel()-4)*{fmt_float(step, 5)}'
        )

    elif args.quant == "q4":
        # 3 params per byte: 4^3=64 <= 92
        pad = (3 - len(codes_np) % 3) % 3
        if pad:
            codes_np = np.concatenate([codes_np, np.zeros(pad, np.int64)])
        b = codes_np[0::3] * 16 + codes_np[1::3] * 4 + codes_np[2::3]
        if b[-1] + 35 == 92:
            b[-1] = 56
        pay = encode_rb92(b)
        step = s_val / 1.5
        unpack = (
            f'b=frombuffer(rb"{pay}","u1")-35.\n'
            f'a=(c_[b//16,b//4%4,b%4].ravel()-1.5)*{fmt_float(step, 5)}'
        )

    elif args.quant == "q20":
        # 3 params per 2 bytes: 20^3=8000 <= 8464 = 92^2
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
        unpack = (
            f'b=frombuffer(rb"{pay}","u1")-35.\n'
            f'b=b[::2]*92+b[1::2]\n'
            f'a=(c_[b//400,b//20%20,b%20].ravel()-9.5)*{fmt_float(step, 5)}'
        )

    elif args.quant.startswith("q"):
        # Arbitrary base-Q packed into big-int base-92!
        Q = int(args.quant[1:])
        n = 0
        for v in reversed(codes_np.tolist()):
            n = n * Q + int(v)
        # Ensure not ending in backslash
        while True:
            digits = []
            tmp = n
            while tmp > 0:
                tmp, r = divmod(tmp, 92)
                digits.append(r)
            digits.reverse()
            if digits and digits[-1] + 35 == 92:
                # nudge LSB param slightly
                codes_np[-1] = max(0, codes_np[-1] - 1) if codes_np[-1] > 0 else 1
                n = 0
                for v in reversed(codes_np.tolist()):
                    n = n * Q + int(v)
            else:
                break
        pay = "".join(chr(d + 35) for d in digits)
        half = (Q - 1) / 2.0
        step = s_val / half
        # Power of 2 uses faster/shorter bit shift!
        if (Q & (Q - 1)) == 0:
            bits = Q.bit_length() - 1
            mask = Q - 1
            unpack = (
                f'n=0\nfor c in rb"{pay}":n=n*92+c-35\n'
                f'a=(array([n>>i*{bits}&{mask}for i in range({P})])-{fmt_float(half, 1)})*{fmt_float(step, 5)}'
            )
        else:
            unpack = (
                f'n=0\nfor c in rb"{pay}":n=n*92+c-35\n'
                f'a=[]\nfor _ in[0]*{P}:a+=[n%{Q}];n//={Q}\n'
                f'a=(array(a)-{fmt_float(half, 1)})*{fmt_float(step, 5)}'
            )

    elif args.quant.startswith("vq"):
        M = int(args.quant[2:])
        if codes_np[-1] + 35 == 92:
            codes_np[-1] = 56
        pay = encode_rb92(codes_np)
        k_str = ",".join(str(i) for i in range(1, M + 1))
        scale_eff = s_val / vq_std
        if args.vq_kind == "sinsin":
            c1 = ",".join(fmt_float(i ** 1.7, 3) for i in range(1, M + 1))
            c2 = ",".join(fmt_float(i * 2.3 + 1.0, 2) for i in range(1, M + 1))
            unpack = (
                f'b=frombuffer(rb"{pay}","u1")[:,None]+0.\n'
                f'a=(sin(b*[{c1}])+sin(b*[{c2}])).ravel()*{fmt_float(scale_eff, 5)}'
            )
        elif args.vq_kind == "sinpow":
            unpack = (
                f'b=frombuffer(rb"{pay}","u1")[:,None]+0.\n'
                f'a=sin(b**c_[1:{M+1}]).ravel()*{fmt_float(scale_eff, 5)}'
            )
        else:
            raise ValueError(args.vq_kind)
    else:
        raise ValueError(args.quant)

    # Layer loop
    hh = H * H
    st = hh + H
    i0 = 3 * H + H
    o0 = H * 4
    if arch == "mlp":
        idxs = ",".join(str(i0 + t * st) for t in range(L - 1))
        i_out = i0 + (L - 1) * st
        layer_code = (
            f" h=sin(x@a[:{3*H}].reshape(3,{H})+a[{3*H}:{i0}])\n"
            f" for i in {idxs}:h=sin(h@a[i:i+{hh}].reshape({H},{H})+a[i+{hh}:i+{st}])\n"
        )
    elif arch == "shared_w_nob":
        i_out = i0 + st
        layer_code = (
            f" h=sin(x@a[:{3*H}].reshape(3,{H})+a[{3*H}:{i0}])\n"
            f" for _ in[0]*{L-1}:h=sin(h@a[{i0}:{i0+hh}].reshape({H},{H})+a[{i0+hh}:{i_out}])\n"
        )
    else:
        raise ValueError(arch)

    end_slice = f"{i_out+o0}:{i_out+o0+4}" if args.quant.startswith("vq") or args.quant in ("q9", "q4", "q20") else f"{i_out+o0}:"
    if can_flip:
        out_code = (
            f" z=1/(1+exp(h@a[{i_out}:{i_out+o0}].reshape({H},4)+a[{end_slice}]))\n"
            f" return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}\n"
        )
    else:
        out_code = (
            f" z=1/(1+exp(-(h@a[{i_out}:{i_out+o0}].reshape({H},4)+a[{end_slice}])))\n"
            f" return(-diff(cumprod(1-z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}\n"
        )

    sym_line = " x[:,:,0]=abs(x[:,:,0])\n" if args.sym == "abs" else ""
    code = (
        f"from numpy import *\n"
        f"{unpack}\n"
        f"def r(p,f):\n"
        f" m=100;k=arange(m*m);t=p[:3,3]\n"
        f" x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near}:{far}:{N}j][:,None]\n"
        f"{sym_line}"
        f"{layer_code}"
        f"{out_code}"
    )
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="mlp")
    p.add_argument("--H", type=int, default=8)
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--w0", type=float, default=3.0)
    p.add_argument("--sym", default="abs")
    p.add_argument("--sun", default="scalar")
    p.add_argument("--near", type=float, default=2.8)
    p.add_argument("--far", type=float, default=5.4)
    p.add_argument("--N", type=int, default=28)
    p.add_argument("--quant", default="q9")
    p.add_argument("--vq_kind", default="sinsin")
    p.add_argument("--init_ckpt", default="")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--qat_start", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr_s", type=float, default=1e-4)
    p.add_argument("--batch_rays", type=int, default=1024)
    p.add_argument("--polish", type=int, default=0)
    p.add_argument("--val_split", type=int, default=10)
    p.add_argument("--use_all", action="store_true")
    p.add_argument("--eval_every", type=int, default=1500)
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
        a_init, sw_init, meta = init_from_ckpt(args.init_ckpt, device)
        args.H, args.L, args.arch = meta["H"], meta["L"], meta["arch"]
        args.sym, args.sun, args.N = meta["sym"], meta["sun"], meta["N"]
        args.near, args.far = meta["near"], meta["far"]
    else:
        a_init = init_folded_params(args.H, args.L, args.arch, args.w0, args.sym, device)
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
        {"params": [sun_w], "lr": args.lr * 0.2},
        {"params": [s_param], "lr": args.lr_s},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.03)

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
            a_q, codes = ste_quant_vec(a, s_param, args.quant, E)
        else:
            a_q, codes = a, None

        pred = forward_folded(a_q, sun_w, pts, ro_b, args.H, args.L, args.arch, args.sym, args.sun)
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
                preds = render_eval(a_ev, sun_w, va_ro, va_rd, args.near, args.far, args.N, args.H, args.L, args.arch, args.sym, args.sun)
                pm, pmin, pmax = psnr_stats(preds, va_gt)
                if (pm >= best_p) and (step >= args.qat_start or args.quant == "fp32"):
                    best_p = pm
                    best_pack = (pm, pmin, pmax, c_ev.clone() if c_ev is not None else None, float(s_param.abs().item()), sun_w.detach().clone())
                if args.verbose:
                    print(f"step {step:5d}/{args.steps} | loss {loss.item():.5f} | s {float(s_param.abs()):.3f} | val {pm:.2f} (min {pmin:.2f}, max {pmax:.2f}) | {time.time()-t0:.1f}s", flush=True)

    pm, pmin, pmax, codes, s_val, sw_best = best_pack
    if args.polish > 0 and codes is not None:
        codes = polish_discrete(codes, s_val, sw_best, tr_ro, tr_rd, tr_gt, args, E=E, passes=args.polish)
        with torch.no_grad():
            if args.quant.startswith("q"):
                Q = int(args.quant[1:])
                half = (Q - 1) / 2.0
                a_ev = (codes.float() - half) / half * s_val
            else:
                a_ev = (E[codes] * s_val).reshape(-1)[:P]
            preds = render_eval(a_ev, sw_best, va_ro, va_rd, args.near, args.far, args.N, args.H, args.L, args.arch, args.sym, args.sun)
            pm, pmin, pmax = psnr_stats(preds, va_gt)

    print(f"DONE {args.arch} H={args.H} L={args.L} N={args.N} quant={args.quant} P={P} s={s_val:.4f} val={pm:.3f} (min {pmin:.2f}, max {pmax:.2f}) time={time.time()-t0:.1f}s", flush=True)

    if args.emit and codes is not None:
        code_str = build_submission(codes, s_val, sw_best, args, vq_std=vq_std)
        with open(args.emit, "w", encoding="ascii") as f:
            f.write(code_str)
        print(f"EMITTED {args.emit}: {len(code_str.encode('ascii'))} B", flush=True)
        if args.run_eval:
            subprocess.run(["/opt/anaconda3/bin/python", "eval.py", args.emit], check=False)


if __name__ == "__main__":
    main()
