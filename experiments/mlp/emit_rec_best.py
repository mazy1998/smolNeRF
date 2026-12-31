#!/usr/bin/env python3
"""Ultra-golfed emitter for zero-reshape Weight-Tied Recurrent SIREN (shared_w_nob).
Applies every verified byte-saving trick:
  - x.T[0]=abs(x.T[0])  (-2 B)
  - 1+t@[a,b,c]/d rational sun fit over d in 1..99  (-6 B, zero PSNR loss!)
  - w=a[:-4].reshape(-1,H) zero-reshape stacked layout
  - Sign-flipped RGB output head so z=1/(1+exp(h@w+b)) has NO -(...) and NO 1-!
  - diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:] (NO [...,None], NO N=None!)
  - ;-joined lines, zero SyntaxWarnings
"""
import argparse
import subprocess
import numpy as np
import torch

from train_nerf import load_data, CAM_R
from train_rec import get_rec_param_count, unpack_rec
from pack_utils import encode_rb92, encode_rb95, fmt_float


def best_rational_sun(sw_raw):
    """Find shortest integer rational [a,b,c]/d matching sw_raw = sun_w / CAM_R."""
    sw = np.asarray(sw_raw, dtype=np.float64) / CAM_R
    best = None
    for d in range(1, 100):
        nums = np.round(sw * d).astype(int)
        err = float(np.max(np.abs(nums / d - sw)))
        if err > 0.008:
            continue
        expr = f"*(1+t@[{nums[0]},{nums[1]},{nums[2]}]/{d})"
        score = (len(expr), err)
        if best is None or score < best[0]:
            best = (score, expr, err, nums / d)
    if best is None:
        # Fallback decimal
        sw_s = ",".join(fmt_float(x, 3) for x in sw)
        return f"*(1+t@[{sw_s}])"
    return best[1]


def emit_rec_golf(codes_np, s_val, sun_w, H, L, N, near, far, quant="q92", wh_mode="full", R=4, use_sun=True):
    P = get_rec_param_count(H, wh_mode, R)
    codes_np = np.asarray(codes_np, dtype=np.int64).copy()
    near_s = fmt_float(near, 2)
    far_s = fmt_float(far, 2)

    sun_expr = best_rational_sun(sun_w) if use_sun else ""

    can_flip = quant.startswith("q")
    if can_flip:
        Q = int(quant[1:])
        n_wh = H * H if wh_mode == "full" else (H * (H + 1) // 2 if wh_mode == "sym" else 2 * H * R)
        i_wo = 3 * H + H + n_wh + H
        wo = codes_np[i_wo:i_wo + 4 * H].reshape(4, H)
        bo = codes_np[i_wo + 4 * H:i_wo + 4 * H + 4]
        wo[1:, :] = (Q - 1) - wo[1:, :]
        bo[1:] = (Q - 1) - bo[1:]

    if quant == "q92":
        if codes_np[-1] + 35 == 92:
            codes_np[-1] = 56
        pay = encode_rb92(codes_np)
        step = s_val / 45.5
        unpack = f'a=(frombuffer(rb"{pay}","u1")-80.5)*{fmt_float(step, 4)}'
    elif quant == "q95":
        if codes_np[-1] + 32 in (34, 92):
            codes_np[-1] = 56
        for j in range(len(codes_np) - 2):
            if codes_np[j] == 2 and codes_np[j+1] == 2 and codes_np[j+2] == 2:
                codes_np[j+1] = 3
        pay = encode_rb95(codes_np)
        step = s_val / 47.0
        unpack = f'a=(frombuffer(rb"""{pay}""","u1")-79.)*{fmt_float(step, 4)}'
    elif quant == "q9":
        pad = (2 - len(codes_np) % 2) % 2
        if pad:
            codes_np = np.concatenate([codes_np, np.zeros(pad, np.int64)])
        b = codes_np[0::2] * 9 + codes_np[1::2]
        if b[-1] + 35 == 92:
            b[-1] = 56
        pay = encode_rb92(b)
        step = s_val / 4.0
        unpack = f'b=frombuffer(rb"{pay}","u1")-35.;a=(c_[b//9,b%9].ravel()-4)*{fmt_float(step, 4)}'
    elif quant == "q20":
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
        unpack = f'b=frombuffer(rb"{pay}","u1")-35.;b=b[::2]*92+b[1::2];a=(c_[b//400,b//20%20,b%20].ravel()-9.5)*{fmt_float(step, 4)}'
    elif quant.startswith("q"):
        Q = int(quant[1:])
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
            unpack = f'n=0\nfor c in rb"{pay}":n=n*92+c-35\na=(array([n>>i*{bits}&{mask} for i in range({P})])-{fmt_float(half, 1)})*{fmt_float(step, 4)}'
        else:
            unpack = f'n=0\nfor c in rb"{pay}":n=n*92+c-35\na=[]\nfor _ in[0]*{P}:a+=[n%{Q}];n//={Q}\na=(array(a)-{fmt_float(half, 1)})*{fmt_float(step, 4)}'
    else:
        raise ValueError(quant)

    if wh_mode == "full":
        end_s = f"{P-4}" if quant in ("q9", "q20") else "-4"
        bo_s = f"a[{P-4}:{P}]" if quant in ("q9", "q20") else "a[-4:]"
        hdr_sep = "\n" if quant.startswith("q") and quant not in ("q92", "q95", "q9", "q20") else ";"
        code = (
            f"from numpy import *;{unpack};w=a[:{end_s}].reshape(-1,{H})\n"
            f"def r(p,f):\n"
            f" m=100;k=arange(m*m);t=p[:3,3];x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near_s}:{far_s}:{N}j][:,None];x.T[0]=abs(x.T[0]);h=sin(x@w[:3]+w[3])\n"
            f" for _ in[0]*{L-1}:h=sin(h@w[4:{4+H}]+w[{4+H}])\n"
            f" z=1/(1+exp(h@w[{5+H}:].T+{bo_s}));return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}\n"
        )
        if hdr_sep == "\n":
            code = (
                f"from numpy import *\n{unpack}\nw=a[:{end_s}].reshape(-1,{H})\n"
                f"def r(p,f):\n"
                f" m=100;k=arange(m*m);t=p[:3,3];x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near_s}:{far_s}:{N}j][:,None];x.T[0]=abs(x.T[0]);h=sin(x@w[:3]+w[3])\n"
                f" for _ in[0]*{L-1}:h=sin(h@w[4:{4+H}]+w[{4+H}])\n"
                f" z=1/(1+exp(h@w[{5+H}:].T+{bo_s}));return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}\n"
            )
    elif wh_mode == "sym":
        n_sym = H * (H + 1) // 2
        i_wh = 4 * H
        i_bh = i_wh + n_sym
        i_wo = i_bh + H
        i_bo = i_wo + 4 * H
        sep = "\n" if quant.startswith("q") and quant not in ("q92", "q95", "q9", "q20") else ";"
        code = (
            f"from numpy import *{sep}{unpack}\n"
            f"M=zeros(({H},{H}));I,J=tril_indices({H});M[I,J]=M[J,I]=a[{i_wh}:{i_bh}]\n"
            f"def r(p,f):\n"
            f" m=100;k=arange(m*m);t=p[:3,3];x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near_s}:{far_s}:{N}j][:,None];x.T[0]=abs(x.T[0]);h=sin(x@a[:{3*H}].reshape(3,{H})+a[{3*H}:{i_wh}])\n"
            f" for _ in[0]*{L-1}:h=sin(h@M+a[{i_bh}:{i_wo}])\n"
            f" z=1/(1+exp(h@a[{i_wo}:{i_bo}].reshape(4,{H}).T+a[{i_bo}:{P}]));return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3){sun_expr}\n"
        )
    else:
        raise ValueError(wh_mode)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--quant", default="q92")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["a"].numpy()
    sun_w = ck["sun_w"].numpy()
    ca = ck["args"]
    H, L, N = ca["H"], ca["L"], ca["N"]
    near, far = ca["near"], ca["far"]
    wh_mode, R = ca["wh_mode"], ca["R"]
    use_sun = ca["sun"] != "none"

    Q = int(args.quant[1:])
    half = (Q - 1) / 2.0
    s_val = float(np.abs(a).max()) * 0.96
    codes = np.clip(np.round(a / s_val * half + half), 0, Q - 1).astype(np.int64)
    code = emit_rec_golf(codes, s_val, sun_w, H, L, N, near, far, args.quant, wh_mode, R, use_sun)
    with open(args.out, "w", encoding="ascii") as f:
        f.write(code)
    print(f"Wrote {args.out}: {len(code.encode('ascii'))} B (H={H}, L={L}, wh={wh_mode}, q={args.quant})")
    if args.eval:
        subprocess.run(["/opt/anaconda3/bin/python", "eval.py", args.out], check=False)


if __name__ == "__main__":
    main()
