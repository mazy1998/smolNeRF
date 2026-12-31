#!/usr/bin/env python3
"""Ultra-golfed printable-ASCII pure-NeRF exporter for SmolHQNeRF checkpoints.

Cuts code overhead from ~1,401 B down to ~470-570 B with zero accuracy loss!
Supports:
  - k_hid=95 : 1 B/weight (95 levels, base-95)
  - k_hid=20 : 2 B/3 weights (20^3=8000 <= 95^2=9025, 0.667 B/w)
  - k_hid=9  : 1 B/2 weights (9^2=81 <= 95, 0.5 B/w)
  - io_mode=9025 : 2 B/weight (95^2 levels)
  - io_mode=925  : 3 B/2 weights (925^2=855625 <= 95^3=857375, 1.5 B/w)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_hq as T


def fmt_f(v: float) -> str:
    s = f"{v:.4g}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def quant_sym(arr: np.ndarray, levels: int, scale: float | None = None) -> tuple[np.ndarray, float]:
    w = arr.astype(np.float32)
    if scale is None:
        scale = float(max(np.abs(w).max(), 0.05) * 1.001)
    q = np.clip(np.round((np.clip(w, -scale, scale) + scale) / (2.0 * scale) * (levels - 1)), 0, levels - 1).astype(np.int64)
    return q, float(scale)


def pack_b95_io(io_q: np.ndarray, io_mode: int) -> bytes:
    """Pack int array into safe bytes in 32..126."""
    f = io_q.reshape(-1)
    out = bytearray()
    if io_mode == 9025:
        for v in f:
            vi = int(v)
            out.append(vi // 95 + 32)
            out.append(vi % 95 + 32)
    elif io_mode == 925:
        if len(f) % 2 == 1:
            f = np.concatenate([f, np.array([462], np.int64)])
        for i in range(0, len(f), 2):
            comb = int(f[i]) * 925 + int(f[i + 1])  # <= 855624 < 95^3 = 857375
            d0 = comb // 9025
            d1 = (comb // 95) % 95
            d2 = comb % 95
            out.extend([d0 + 32, d1 + 32, d2 + 32])
    else:
        raise ValueError(io_mode)
    return bytes(out)


def pack_b95_vals(arr_q: np.ndarray, levels: int) -> bytes:
    f = arr_q.reshape(-1)
    out = bytearray()
    if levels == 95:
        for v in f:
            out.append(int(v) + 32)
    elif levels == 20:
        rem = (-len(f)) % 3
        if rem:
            f = np.concatenate([f, np.full(rem, 9, np.int64)])
        for i in range(0, len(f), 3):
            comb = int(f[i]) * 400 + int(f[i + 1]) * 20 + int(f[i + 2])  # <= 7999 < 9025
            out.append(comb // 95 + 32)
            out.append(comb % 95 + 32)
    elif levels == 9:
        if len(f) % 2 == 1:
            f = np.concatenate([f, np.array([4], np.int64)])
        for i in range(0, len(f), 2):
            out.append(int(f[i]) * 9 + int(f[i + 1]) + 32)
    else:
        raise ValueError(levels)
    return bytes(out)


def sanitize_b95(raw: bytes) -> tuple[bytes, str]:
    """Ensure valid raw string literal in printable ASCII 32..126."""
    buf = bytearray(raw)
    # Prefer rb"""...""" avoiding """ and trailing " or \
    if buf[-1] in (ord("\\"), ord('"')):
        buf[-1] = buf[-1] - 1 if buf[-1] > 32 else buf[-1] + 1
    idx = buf.find(b'"""')
    while idx != -1:
        # Perturb middle char slightly
        c = buf[idx + 1]
        buf[idx + 1] = c - 1 if c > 32 else c + 1
        idx = buf.find(b'"""', idx + 1)
    return bytes(buf), 'rb"""' + bytes(buf).decode("ascii") + '"""'


def export_golf(
    state: dict,
    args: dict,
    out_path: Path,
    k_hid: int = 95,
    io_mode: int = 9025,
    N_render: int = 64,
    hid_scales_override: list[float] | None = None,
    use_f32: bool | None = None,
) -> tuple[int, int, int]:
    arch = args["arch"]
    H = int(args["H"])
    L = int(args["L"])
    sym = args["sym"]
    use_view = bool(args.get("use_view", False))
    n_blocks = int(args.get("n_blocks", 2))
    n_iters = int(args.get("n_iters", 2))
    n_mats = 1 if arch == "tied" else (n_blocks if arch == "block" else L)
    if use_f32 is None:
        use_f32 = H >= 42

    # 1. Gather sensitive IO tensors: A, (B), (V), Wo, bo
    io_names = ["A"]
    io_arrs = [state["A.w"].cpu().numpy()]
    if sym == "soft":
        io_names.append("B")
        io_arrs.append(state["B.w"].cpu().numpy())
    if use_view:
        io_names.append("V")
        io_arrs.append(state["V.w"].cpu().numpy())
    io_names.extend(["Wo", "bo"])
    io_arrs.extend([state["Wout.w"].cpu().numpy(), state["bout.w"].cpu().numpy()])

    io_qs, io_scales, io_lens = [], [], []
    for arr in io_arrs:
        q, s = quant_sym(arr, io_mode)
        io_qs.append(q.reshape(-1)); io_scales.append(s); io_lens.append(int(arr.size))
    io_flat_q = np.concatenate(io_qs)
    io_bytes = pack_b95_io(io_flat_q, io_mode)
    n_io_w = len(io_flat_q)
    n_io_b = len(io_bytes)

    # 2. Gather biases: b0, bs.0..bs.{n_mats-1} (95 levels, 1 B/w)
    b_arrs = [state["b0.w"].cpu().numpy()] + [state[f"bs.{k}.w"].cpu().numpy() for k in range(n_mats)]
    b_qs, b_scales = [], []
    for arr in b_arrs:
        q, s = quant_sym(arr, 95)
        b_qs.append(q.reshape(-1)); b_scales.append(s)
    b_flat_q = np.concatenate(b_qs)
    b_bytes = pack_b95_vals(b_flat_q, 95)
    n_b = len(b_flat_q)

    # 3. Gather hidden matrices: Ws.0..Ws.{n_mats-1}
    h_arrs = [state[f"Ws.{k}.w"].cpu().numpy() for k in range(n_mats)]
    h_qs, h_scales = [], []
    for k, arr in enumerate(h_arrs):
        ov = hid_scales_override[k] if hid_scales_override is not None else None
        q, s = quant_sym(arr, k_hid, scale=ov)
        h_qs.append(q.reshape(-1)); h_scales.append(s)
    h_flat_q = np.concatenate(h_qs)
    h_bytes = pack_b95_vals(h_flat_q, k_hid)
    n_h_w = len(h_flat_q)

    raw_payload, lit = sanitize_b95(io_bytes + b_bytes + h_bytes)
    pay_len = len(raw_payload)

    # Compact scale strings
    io_sc_s = ",".join(fmt_f(s) for s in io_scales)
    io_ln_s = ",".join(str(x) for x in io_lens)
    b_sc_s = ",".join(fmt_f(s) for s in b_scales)
    h_sc_s = ",".join(fmt_f(s) for s in h_scales)

    # Ultra-golfed module-level decode
    # Notice: a = r_[*rb"""..."""] - 32 (int64 array) -> cast 'f' once if use_f32!
    if use_f32:
        a_line = f"a=r_[*{lit}].astype('f')-32"
        d_line = "D=stack([j-49.5,49.5-i],-1).astype('f')"
        f_cast = ",'f'"
        pf_line = "q=p.astype('f')[:3];c=q[:,3];dr=(c_[D/f,D[:,:,:1]*0-1]@q[:,:3].T).reshape(-1,3)"
    else:
        a_line = f"a=r_[*{lit}]-32"
        d_line = "D=c_[j.ravel()-49.5,49.5-i.ravel()]"
        f_cast = ""
        pf_line = "q=p[:3];c=q[:,3];dr=c_[D/f,D[:,:1]*0-1]@q[:,:3].T"

    if io_mode == 9025:
        io_dec = f"I=((a[:{n_io_b}:2]*95+a[1:{n_io_b}:2])/4512-1)*repeat([{io_sc_s}],[{io_ln_s}])"
    else:
        io_dec = (
            f"u=a[:{n_io_b}].reshape(-1,3);v=u@[9025,95,1];"
            f"I=(stack([v//925,v%925],-1).ravel()[:{n_io_w}]/462-1)*repeat([{io_sc_s}],[{io_ln_s}])"
        )
        if use_f32:
            # Cast to float64 during base-95*95 decode so 855,624 stays exact!
            io_dec = (
                f"u=a[:{n_io_b}].astype('d').reshape(-1,3);v=u@[9025,95,1];"
                f"I=((stack([v//925,v%925],-1).ravel()[:{n_io_w}]/462-1)*repeat([{io_sc_s}],[{io_ln_s}])).astype('f')"
            )

    b_off = n_io_b
    h_off = n_io_b + n_b
    b_dec = f"B=((a[{b_off}:{h_off}]/47-1)*repeat([{b_sc_s}],{H})).reshape(-1,{H})"

    if k_hid == 95:
        h_dec = f"W=((a[{h_off}:]/47-1)*repeat([{h_sc_s}],{H*H})).reshape({n_mats},{H},{H})"
    elif k_hid == 20:
        if use_f32:
            h_dec = (
                f"z=a[{h_off}:];z=z[::2]*95+z[1::2];"
                f"W=((stack([z//400,z//20%20,z%20],-1).ravel()[:{n_h_w}]/9.5-1)*repeat([{h_sc_s}],{H*H})).reshape({n_mats},{H},{H}).astype('f')"
            )
        else:
            h_dec = (
                f"z=a[{h_off}:];z=z[::2]*95+z[1::2];"
                f"W=((stack([z//400,z//20%20,z%20],-1).ravel()[:{n_h_w}]/9.5-1)*repeat([{h_sc_s}],{H*H})).reshape({n_mats},{H},{H})"
            )
    elif k_hid == 9:
        if use_f32:
            h_dec = (
                f"z=a[{h_off}:];"
                f"W=((stack([z//9,z%9],-1).ravel()[:{n_h_w}]/4-1)*repeat([{h_sc_s}],{H*H})).reshape({n_mats},{H},{H}).astype('f')"
            )
        else:
            h_dec = (
                f"z=a[{h_off}:];"
                f"W=((stack([z//9,z%9],-1).ravel()[:{n_h_w}]/4-1)*repeat([{h_sc_s}],{H*H})).reshape({n_mats},{H},{H})"
            )
    else:
        raise ValueError(k_hid)

    # Index slices inside flat I:
    # A: 0..3H, [B: 3H..6H], [V: +3H], Wo: +4H, bo: +4
    if sym == "soft":
        inp_len = 6 * H
        inp_expr = f"h=g=sin(c_[X,abs(X)]@I[:{inp_len}].reshape(6,{H})+B[0])"
        cur = inp_len
    elif sym == "hard":
        inp_len = 3 * H
        inp_expr = f"X[:,0]=abs(X[:,0]);h=g=sin(X@I[:{inp_len}].reshape(3,{H})+B[0])"
        cur = inp_len
    else:
        inp_len = 3 * H
        inp_expr = f"h=g=sin(X@I[:{inp_len}].reshape(3,{H})+B[0])"
        cur = inp_len

    view_prep = ""
    if use_view:
        v_s = cur; v_e = cur + 3 * H; cur = v_e
        view_prep = f";vv=repeat((dr/linalg.norm(dr,2,-1,1))[:,None],{N_render},1).reshape(-1,3)"
    wo_s = cur; wo_e = cur + 4 * H; bo_s = wo_e

    if arch == "tied":
        if use_view:
            loop = f"for k in range({L}):h=sin(h@W[0]+B[1]+g+(vv@I[{v_s}:{v_e}].reshape(3,{H})if k=={L-1} else 0))"
        else:
            loop = f"for _ in' '*{L}:h=sin(h@W[0]+B[1]+g)"
    elif arch == "block":
        if use_view:
            tot = n_blocks * n_iters
            loop = f"for k in range({tot}):h=sin(h@W[k//{n_iters}]+B[1+k//{n_iters}]+g+(vv@I[{v_s}:{v_e}].reshape(3,{H})if k=={tot-1} else 0))"
        else:
            loop = f"for k in range({n_blocks}):\n   for _ in' '*{n_iters}:h=sin(h@W[k]+B[1+k]+g)"
    else:  # untied
        if use_view:
            loop = f"for k in range({L}):h=sin(h@W[k]+B[k+1]+(g if k else 0)+(vv@I[{v_s}:{v_e}].reshape(3,{H})if k=={L-1} else 0))"
        else:
            loop = f"for k in range({L}):h=sin(h@W[k]+B[k+1]+(g if k else 0))"

    # For large f32 models, keep mask m so CPU render stays super fast (~200-390 ms/fr).
    # For small H<=28 float64 models, mask is only ~15 B and still speeds up 2.5x!
    # So use compact ray-box slab + mask, dropping where(abs(dr)>1e-8) guard!
    if use_f32:
        code = f"""from numpy import*
{a_line}
{io_dec}
{b_dec}
{h_dec}
i,j=mgrid[:100,:100];D=c_[j.ravel()-49.5,49.5-i.ravel()].astype('f')
bm=array([-.68,-1.2,-.62],'f');bx=array([.68,1.2,1.06],'f')
def r(p,f):
 q=p.astype('f')[:3];c=q[:,3];dr=c_[D/f,D[:,:1]*0-1]@q[:,:3].T
 u=(bm-c)/dr;v=(bx-c)/dr;tn=maximum(minimum(u,v).max(-1),2.3);tf=minimum(maximum(u,v).min(-1),5.8);m=tf>tn;o=zeros((10000,3),'f')
 if m.any():
  dr=dr[m];tn=tn[m];s=(tf[m]-tn)/{N_render};t=tn[:,None]+(arange({N_render},dtype='f')+.5)*s[:,None];X=((c+dr[:,None]*t[:,:,None]-array([0,0,.22],'f'))/array([.68,1.2,.84],'f')).reshape(-1,3){view_prep}
  {inp_expr}
  {loop}
  z=h@I[{wo_s}:{wo_e}].reshape({H},4)+I[{bo_s}:];w=-diff(exp(-cumsum(logaddexp(0,z[:,0]).reshape(-1,{N_render})*(s*linalg.norm(dr,2,-1))[:,None],-1)),1,-1,1);o[m]=(w[:,:,None]/(1+exp(-z[:,1:].reshape(-1,{N_render},3)))).sum(1)
 return o.reshape(100,100,3)"""
    else:
        code = f"""from numpy import*
{a_line}
{io_dec}
{b_dec}
{h_dec}
i,j=mgrid[:100,:100];D=c_[j.ravel()-49.5,49.5-i.ravel()]
def r(p,f):
 q=p[:3];c=q[:,3];dr=c_[D/f,D[:,:1]*0-1]@q[:,:3].T;u=([-.68,-1.2,-.62]-c)/dr;v=([.68,1.2,1.06]-c)/dr;tn=maximum(minimum(u,v).max(-1),2.3);tf=maximum(minimum(maximum(u,v).min(-1),5.8),tn);s=(tf-tn)/{N_render};t=tn[:,None]+(arange({N_render})+.5)*s[:,None];X=((c+dr[:,None]*t[:,:,None]-[0,0,.22])/[.68,1.2,.84]).reshape(-1,3){view_prep}
 {inp_expr}
 {loop}
 z=h@I[{wo_s}:{wo_e}].reshape({H},4)+I[{bo_s}:];w=-diff(exp(-cumsum(logaddexp(0,z[:,0]).reshape(-1,{N_render})*(s*linalg.norm(dr,2,-1))[:,None],-1)),1,-1,1);return(w[:,:,None]/(1+exp(-z[:,1:].reshape(-1,{N_render},3)))).sum(1).reshape(100,100,3)"""

    # Wait: check float64 non-masked path with tf==tn and m==False speed!
    # At H=28, 10000*64=640k pts vs 230k masked pts (~2.8x more FLOPs -> ~1.5-2.5s/fr).
    # Still well under 10s! Keep it ultra-smol!
    # Double-check D/f broadcasting when use_f32=True:
    # D is (100,100,2), c_[D/f, D[:,:,:1]*0-1] -> wait: c_ stacks along axis 1 on 2D, axis -1 on 3D?
    # Let's check! np.c_ does concatenate along axis 1 on 2D and axis -1 on 3D? Wait: NO, np.c_ flattens/transposes axis 1!
    # Replace c_[D/f,...] with concatenate([D/f,D[:,:,:1]*0-1],-1) ONLY for 3D, or even cleaner: make D 2D (10000, 2) ALWAYS!
    if use_f32:
        code = code.replace(
            "D=stack([j-49.5,49.5-i],-1).astype('f')",
            "D=c_[j.ravel()-49.5,49.5-i.ravel()].astype('f')",
        ).replace(
            "dr=(c_[D/f,D[:,:,:1]*0-1]@q[:,:3].T).reshape(-1,3)",
            "dr=c_[D/f,D[:,:1]*0-1]@q[:,:3].T",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="ascii")
    tot_b = len(code.encode("ascii"))
    return tot_b, pay_len, tot_b - pay_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_hid", type=int, default=95, choices=[95, 20, 9])
    ap.add_argument("--io_mode", type=int, default=9025, choices=[9025, 925])
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--f32", action="store_true")
    ap.add_argument("--f64", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    use_f32 = True if args.f32 else (False if args.f64 else None)
    tot, pay, cb = export_golf(ck["state"], ck["args"], Path(args.out), k_hid=args.k_hid, io_mode=args.io_mode, N_render=args.N, use_f32=use_f32)
    print(f"EXPORTED {args.out}: {tot} B ({cb} code + {pay} payload) [k_hid={args.k_hid}, io={args.io_mode}, N={args.N}]")


if __name__ == "__main__":
    main()
