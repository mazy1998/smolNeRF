#!/usr/bin/env python3
"""Emit ultra-golfed H=8 L=4 (284-param) SIREN NeRF with global q92 (or q95) packing."""
import argparse
import subprocess
import numpy as np
import torch

from golf_export import extract_folded_mlp, pack_flat_params, render_numpy_mlp, np_psnr, unpack_flat_params
from train_nerf import load_data, CAM_R
from pack_utils import encode_rb92, encode_rb95, fmt_float


def make_code(m, payload_q, scale, sun_w, use_rb95=False, n_samples=28):
    # Check payload safety
    if use_rb95:
        s_pay = encode_rb95(payload_q)
        half = 47
        pay_expr = f'frombuffer(rb"""{s_pay}""","u1")-{32+half}'
    else:
        s_pay = encode_rb92(payload_q)
        half = 45.5
        pay_expr = f'frombuffer(rb"{s_pay}","u1")-{35+half}'

    # Format scale
    s_str = fmt_float(scale / half, 5)
    # Sun multiplier: *(1 + p[0,3]*a + p[1,3]*b + p[2,3]*c)
    if sun_w is not None:
        sw = sun_w / CAM_R
        terms = []
        for idx, val in enumerate(sw):
            v_str = fmt_float(float(val), 3)
            if v_str == "0":
                continue
            if v_str.startswith("-"):
                terms.append(f"{v_str}*p[{idx},3]")
            else:
                terms.append(f"+{v_str}*p[{idx},3]")
        sun_expr = "*(1" + "".join(terms) + ")" if terms else ""
    else:
        sun_expr = ""

    H = m["H"]
    L = m["L"]
    near = fmt_float(m["near"], 2)
    far = fmt_float(m["far"], 2)
    i0 = 3 * H + H
    hh = H * H
    st = hh + H
    o0 = H * 4
    o1 = o0 + 4

    # Compact golfed code!
    code = (
        f"from numpy import *\n"
        f"a=({pay_expr})*{s_str}\n"
        f"def r(p,f):\n"
        f" k=arange(1e4);N=None;m=100;i={i0}\n"
        f" x=p[:3,3]+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[{near}:{far}:{n_samples}j][:,N]\n"
        f" x[:,:,0]=abs(x[:,:,0])\n"
        f" h=sin(x@a[:{3*H}].reshape(3,{H})+a[{3*H}:{i0}])\n"
        f" for _ in range({L-1}):h=sin(h@a[i:i+{hh}].reshape({H},{H})+a[i+{hh}:i+{st}]);i+={st}\n"
        f" z=1/(1+exp(-(h@a[i:i+{o0}].reshape({H},4)+a[i+{o0}:i+{o1}])))\n"
        f" return(-diff(cumprod(1-z[...,0],0),1,0,1)[...,N]*z[...,1:]).sum(0).reshape(m,m,3){sun_expr}\n"
    )
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default="submissions/mlp_h8l4_q92.py")
    ap.add_argument("--rb95", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m = extract_folded_mlp(ck)
    flat, _ = pack_flat_params(m)
    _, _, va_imgs, va_poses, focal = load_data(10)

    levels = 95 if args.rb95 else 92
    half = (levels - 1) / 2.0
    # Search optimal clip scale
    best = None
    for cs in np.linspace(0.65, 1.0, 15):
        s = float(np.abs(flat).max()) * cs
        q = np.clip(np.round(flat / s * half + half), 0, levels - 1).astype(np.int64)
        # Ensure no trailing backslash (byte 92)
        if not args.rb95 and q[-1] + 35 == 92:
            q[-1] = 56
        deq = (q - half) / half * s
        mq = unpack_flat_params(m, deq)
        pm, pmin, pmax = np_psnr(render_numpy_mlp(mq, va_poses, focal), va_imgs)
        if best is None or pm > best[0]:
            best = (pm, pmin, pmax, cs, s, q)
    pm, pmin, pmax, cs, s, q = best
    print(f"Best clip={cs:.3f} s={s:.4f} -> internal val {pm:.3f} dB (min {pmin:.2f}, max {pmax:.2f})")

    code = make_code(m, q, s, m["sun_w"], use_rb95=args.rb95, n_samples=m["N"])
    with open(args.out, "w", encoding="ascii") as f:
        f.write(code)
    print(f"Wrote {args.out}: {len(code.encode('ascii'))} bytes")
    subprocess.run(["/opt/anaconda3/bin/python", "eval.py", args.out], check=False)


if __name__ == "__main__":
    main()
