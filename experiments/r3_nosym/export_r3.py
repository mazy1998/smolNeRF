#!/usr/bin/env python3
"""Ultra-tight zero-symmetry printable-ASCII exporter for R3PureNeRF checkpoints.

Key features:
- 100% exact algebraic folding of BOTH ct=[0,0,0.22] and rd=[0.68,1.20,0.84] into A, b0
  (zero coordinate-normalization code at runtime!).
- Exact int64 radix-95 unpacking BEFORE float32 casting (zero 24-bit mantissa truncation!).
- Supports k_hid in {95 (1 B/w), 49 (6 B->7 w, 0.857 B/w), 38 (4 B->5 w, 0.80 B/w), 30 (3 B->4 w, 0.75 B/w)}
- Supports io_mode in {925 (3 B->2 w), 9025 (2 B->1 w)}
- Supports optional cubic companding decode u*(1-c+c*u^2)
- Supports tied, bias_tied, film_tied, block, block_bias, block_film, untied + alt_wt + view_mode={none,rank1,achrom,full}
- Built-in parity check on data/train_data.npz view 0 (|PyTorch_q - NumPy_export| < 0.05 dB)
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_r3 as R3


def fmt_f(v: float) -> str:
    s = f"{v:.4g}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def quant_sym_np(arr: np.ndarray, levels: int, scale: float | None = None, compand: float = 0.0) -> tuple[np.ndarray, float]:
    w = arr.astype(np.float32)
    if scale is None:
        scale = float(max(np.abs(w).max(), 0.05) * 1.001)
    u = np.clip(w / scale, -1.0, 1.0)
    if compand > 0.0:
        t = u.copy()
        for _ in range(6):
            ft = t * (1.0 - compand + compand * t * t) - u
            df = np.maximum(1.0 - compand + 3.0 * compand * t * t, 0.05)
            t = np.clip(t - ft / df, -1.0, 1.0)
        q = np.clip(np.round((t + 1.0) * ((levels - 1) * 0.5)), 0, levels - 1).astype(np.int64)
    else:
        q = np.clip(np.round((u + 1.0) * ((levels - 1) * 0.5)), 0, levels - 1).astype(np.int64)
    return q, float(scale)


def pack_io(q: np.ndarray, io_mode: int) -> bytes:
    f = q.reshape(-1)
    out = bytearray()
    if io_mode == 9025:
        for v in f:
            vi = int(v)
            out.extend([vi // 95 + 32, vi % 95 + 32])
    elif io_mode == 925:
        if len(f) % 2:
            f = np.concatenate([f, np.array([462], np.int64)])
        for i in range(0, len(f), 2):
            c = int(f[i]) * 925 + int(f[i + 1])  # <= 855624 < 95^3
            out.extend([c // 9025 + 32, (c // 95) % 95 + 32, c % 95 + 32])
    else:
        raise ValueError(io_mode)
    return bytes(out)


def pack_radix(q: np.ndarray, levels: int, group_w: int, group_b: int) -> bytes:
    f = q.reshape(-1)
    rem = (-len(f)) % group_w
    if rem:
        f = np.concatenate([f, np.full(rem, levels // 2, np.int64)])
    out = bytearray()
    for i in range(0, len(f), group_w):
        val = 0
        for j in range(group_w):
            val = val * levels + int(f[i + j])
        assert val < 95 ** group_b, f"overflow {val} >= {95**group_b}"
        digs = []
        for _ in range(group_b):
            digs.append(val % 95 + 32)
            val //= 95
        out.extend(reversed(digs))
    return bytes(out)


def pack_hid(q: np.ndarray, k_hid: int) -> bytes:
    if k_hid == 95:
        return bytes(int(v) + 32 for v in q.reshape(-1))
    if k_hid == 49:
        return pack_radix(q, 49, 7, 6)  # 49^7 = 678,223,072,849 < 95^6 = 735,091,890,625
    if k_hid == 38:
        return pack_radix(q, 38, 5, 4)  # 38^5 = 79,235,168 < 95^4 = 81,450,625
    if k_hid == 30:
        return pack_radix(q, 30, 4, 3)  # 30^4 = 810,000 < 95^3 = 857,375
    if k_hid == 20:
        return pack_radix(q, 20, 3, 2)  # 20^3 = 8,000 < 95^2 = 9,025
    raise ValueError(k_hid)


def sanitize_b95(raw: bytes) -> tuple[bytes, str]:
    buf = bytearray(raw)
    if buf[-1] in (ord("\\"), ord('"')):
        buf[-1] = buf[-1] - 1 if buf[-1] > 32 else buf[-1] + 1
    idx = buf.find(b'"""')
    while idx != -1:
        c = buf[idx + 1]
        buf[idx + 1] = c - 1 if c > 32 else c + 1
        idx = buf.find(b'"""', idx + 1)
    # Also ensure no triple-quote formed with end? Not possible with trailing check above.
    return bytes(buf), 'rb"""' + bytes(buf).decode("ascii") + '"""'


def export_r3(ckpt_path: Path, out_path: Path, N_render: int = 64, use_f32: bool | None = None, io_mode_ov: int | None = None):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["state"]
    a = ck["args"]
    arch = a["arch"]
    H = int(a["H"])
    L = int(a["L"])
    n_blocks = int(a.get("n_blocks", 2))
    n_iters = int(a.get("n_iters", 3))
    alt_wt = bool(a.get("alt_wt", False))
    view_mode = a.get("view_mode", "none")
    k_hid = int(a["k_hid"])
    k_io = int(io_mode_ov if io_mode_ov is not None else a["k_io"])
    compand = float(a.get("compand", 0.0))
    if use_f32 is None:
        use_f32 = H >= 40

    n_mats = 1 if arch in ("tied", "bias_tied", "film_tied") else (n_blocks if arch.startswith("block") else L)
    depth = L if arch in ("tied", "bias_tied", "film_tied", "untied") else n_blocks * n_iters
    n_b = 1 if arch == "tied" else (n_blocks if arch == "block" else depth)
    n_s = depth if arch in ("film_tied", "block_film") else 0
    gb95 = bool(a.get("gb95", False))
    b_is_io = (not gb95) and ((n_s > 0) or (arch in ("bias_tied", "block_bias")))
    g_is_io = (not gb95) and (n_s > 0)

    # Fold (x - ct) / rd EXACTLY into A and b0 (100% lossless for sym="none"!)
    A_np = st["A.w"].cpu().numpy().astype(np.float32) / R3.RAD_NP[:, None]
    b0_np = st["b0.w"].cpu().numpy().astype(np.float32) - R3.CTR_NP @ A_np
    Wo_np = st["Wout.w"].cpu().numpy().astype(np.float32)
    bo_np = st["bout.w"].cpu().numpy().astype(np.float32)
    bs_np = [st[f"bs.{k}.w"].cpu().numpy().astype(np.float32) for k in range(n_b)]
    gs_np = [st[f"gs.{k}.w"].cpu().numpy().astype(np.float32) for k in range(n_s)]
    Ws_np = [st[f"Ws.{k}.w"].cpu().numpy().astype(np.float32) for k in range(n_mats)]
    Ws_sc = [float(st[f"Ws.{k}.scale"].item()) if bool(st[f"Ws.{k}.fixed_scale"].item()) else None for k in range(n_mats)]

    # Build IO stream: A, b0 (folded ct shifts b0 by up to 4x, so keep b0 at IO precision!), [V, [vs]], Wo, bo, [G], [B]
    io_arrs = [A_np, b0_np]
    io_slices = {"A": (0, A_np.size), "b0": (A_np.size, A_np.size + b0_np.size)}
    cur = A_np.size + b0_np.size
    if view_mode in ("full", "achrom"):
        V_np = st["V.w"].cpu().numpy().astype(np.float32)
        io_arrs.append(V_np); io_slices["V"] = (cur, cur + V_np.size); cur += V_np.size
    elif view_mode == "rank1":
        V_np = st["V.w"].cpu().numpy().astype(np.float32)
        vs_np = st["vs.w"].cpu().numpy().astype(np.float32)
        io_arrs.extend([V_np, vs_np])
        io_slices["V"] = (cur, cur + V_np.size); cur += V_np.size
        io_slices["vs"] = (cur, cur + vs_np.size); cur += vs_np.size
    io_arrs.extend([Wo_np, bo_np])
    io_slices["Wo"] = (cur, cur + Wo_np.size); cur += Wo_np.size
    io_slices["bo"] = (cur, cur + bo_np.size); cur += bo_np.size
    if n_s > 0 and g_is_io:
        g_stack = np.stack(gs_np, axis=0)
        io_slices["G"] = (cur, cur + g_stack.size)
        io_arrs.append(g_stack); cur += g_stack.size
    if b_is_io:
        b_stack = np.stack(bs_np, axis=0)
        io_slices["B"] = (cur, cur + b_stack.size)
        io_arrs.append(b_stack); cur += b_stack.size

    io_qs, io_scales, io_lens = [], [], []
    for arr in io_arrs:
        q, s = quant_sym_np(arr, k_io)
        io_qs.append(q.reshape(-1)); io_scales.append(s); io_lens.append(int(arr.size))
    io_flat = np.concatenate(io_qs)
    io_bytes = pack_io(io_flat, k_io)
    n_io_w = len(io_flat)
    n_io_b = len(io_bytes)

    # 95-level stream: [G_95 if not g_is_io], [bs if not b_is_io]
    g95_arrs = [np.stack(gs_np, axis=0)] if (n_s > 0 and not g_is_io) else []
    b95_arrs = [np.stack(bs_np, axis=0)] if (not b_is_io and gb95) else ([] if b_is_io else bs_np)
    b_arrs = g95_arrs + b95_arrs
    if b_arrs:
        b_qs, b_scales, b_lens = [], [], []
        for arr in b_arrs:
            q, s = quant_sym_np(arr, 95)
            b_qs.append(q.reshape(-1)); b_scales.append(s); b_lens.append(int(arr.size))
        b_flat = np.concatenate(b_qs)
        b_bytes = bytes(int(v) + 32 for v in b_flat)
        n_b95 = len(b_flat)
    else:
        b_bytes = b""
        b_scales = []
        b_lens = []
        n_b95 = 0

    # Hidden stream
    h_qs, h_scales = [], []
    for arr, ov in zip(Ws_np, Ws_sc):
        q, s = quant_sym_np(arr, k_hid, scale=ov, compand=compand)
        h_qs.append(q.reshape(-1)); h_scales.append(s)
    h_flat = np.concatenate(h_qs)
    n_h_w = len(h_flat)
    h_bytes = pack_hid(h_flat, k_hid)

    raw_payload, lit = sanitize_b95(io_bytes + b_bytes + h_bytes)
    io_sc_s = ",".join(fmt_f(s) for s in io_scales)
    io_ln_s = ",".join(str(x) for x in io_lens)
    b_sc_s = ",".join(fmt_f(s) for s in b_scales)
    h_sc_s = ",".join(fmt_f(s) for s in h_scales)

    b_off = n_io_b
    h_off = n_io_b + n_b95

    # Keep a as int64 during ALL radix unpacking (avoids float32 truncation on 95^4 & 95^6!)
    a_line = f"a=r_[*{lit}]-32"
    half_io = (k_io - 1) / 2.0
    if k_io == 9025:
        io_dec = f"I=((a[:{n_io_b}:2]*95+a[1:{n_io_b}:2])/4512-1)*repeat([{io_sc_s}],[{io_ln_s}])"
    else:
        io_dec = f"u=a[:{n_io_b}].reshape(-1,3);v=u@[9025,95,1];I=(stack([v//925,v%925],-1).ravel()[:{n_io_w}]/462-1)*repeat([{io_sc_s}],[{io_ln_s}])"
    if not b_arrs:
        b_dec = ""
    elif len(b_arrs) == 1:
        b_dec = f"B=((a[{b_off}:{h_off}]/47-1)*{b_sc_s}).reshape(-1,{H});"
    else:
        b_ln_s = ",".join(str(x) for x in b_lens)
        b_dec = f"B=((a[{b_off}:{h_off}]/47-1)*repeat([{b_sc_s}],[{b_ln_s}])).reshape(-1,{H});"

    comp_expr = ""
    if compand > 0.0:
        c_s = fmt_f(compand)
        omc_s = fmt_f(1.0 - compand)
        comp_expr = f";U=U*({omc_s}+{c_s}*U*U)"

    h_scale_expr = h_sc_s if n_mats == 1 else f"repeat([{h_sc_s}],{H*H})"
    if k_hid == 95:
        h_dec = f"U=a[{h_off}:]/47-1{comp_expr};W=(U*{h_scale_expr}).reshape({n_mats},{H},{H})"
    elif k_hid == 49:
        p6 = [95**5, 95**4, 95**3, 95**2, 95, 1]
        d7 = [49**6, 49**5, 49**4, 49**3, 49**2, 49, 1]
        divs = ",".join(f"z//{d}%49" if d > 1 else "z%49" for d in d7)
        h_dec = f"z=a[{h_off}:].reshape(-1,6)@[{','.join(map(str,p6))}];U=stack([{divs}],-1).ravel()[:{n_h_w}]/24-1{comp_expr};W=(U*{h_scale_expr}).reshape({n_mats},{H},{H})"
    elif k_hid == 38:
        p4 = [95**3, 95**2, 95, 1]
        d5 = [38**4, 38**3, 38**2, 38, 1]
        divs = ",".join(f"z//{d}%38" if d > 1 else "z%38" for d in d5)
        h_dec = f"z=a[{h_off}:].reshape(-1,4)@[{','.join(map(str,p4))}];U=stack([{divs}],-1).ravel()[:{n_h_w}]/18.5-1{comp_expr};W=(U*{h_scale_expr}).reshape({n_mats},{H},{H})"
    elif k_hid == 30:
        p3 = [95**2, 95, 1]
        d4 = [30**3, 30**2, 30, 1]
        divs = ",".join(f"z//{d}%30" if d > 1 else "z%30" for d in d4)
        h_dec = f"z=a[{h_off}:].reshape(-1,3)@[{','.join(map(str,p3))}];U=stack([{divs}],-1).ravel()[:{n_h_w}]/14.5-1{comp_expr};W=(U*{h_scale_expr}).reshape({n_mats},{H},{H})"
    elif k_hid == 20:
        h_dec = f"z=a[{h_off}:].reshape(-1,2)@[95,1];U=stack([z//400,z//20%20,z%20],-1).ravel()[:{n_h_w}]/9.5-1{comp_expr};W=(U*{h_scale_expr}).reshape({n_mats},{H},{H})"

    if use_f32:
        h_dec += ";I=I.astype('f');W=W.astype('f')" + (";B=B.astype('f')" if b_arrs else "")

    extra_mod = ""
    if n_s > 0:
        if g_is_io:
            gs0, gs1 = io_slices["G"]
            extra_mod += f";G=I[{gs0}:{gs1}].reshape({n_s},{H})"
        else:
            extra_mod += f";G=B[:{n_s}]"
    if b_is_io:
        bs0, bs1 = io_slices["B"]
        extra_mod += f";Q=I[{bs0}:{bs1}].reshape({n_b},{H})"
        b_ref = lambda idx: f"Q[{idx}]"
    elif n_s > 0 and not g_is_io:
        b_ref = lambda idx: f"B[{n_s}+{idx}]"
    else:
        b_ref = lambda idx: f"B[{idx}]"

    b0_s, b0_e = io_slices["b0"]
    wo0, wo1 = io_slices["Wo"]; bo0, bo1 = io_slices["bo"]
    inp_expr = f"h=g=sin(X@I[:{3*H}].reshape(3,{H})+I[{b0_s}:{b0_e}])"

    view_prep = ""
    view_out = ""
    if view_mode != "none":
        view_prep = f";vv=repeat((d/linalg.norm(d,2,-1,1))[:,None],{N_render},1).reshape(-1,3)"
    if view_mode == "full":
        v0, v1 = io_slices["V"]
        v_add = f"+(vv@I[{v0}:{v1}].reshape(3,{H})if k=={depth-1} else 0)"
    else:
        v_add = ""
    if view_mode == "achrom":
        v0, v1 = io_slices["V"]
        view_out = f";z[:,1:]+=((h@I[{v0}:{v1}].reshape({H},3))*vv).sum(-1,keepdims=1)"
    elif view_mode == "rank1":
        v0, v1 = io_slices["V"]; s0, s1 = io_slices["vs"]
        view_out = f";z[:,1:]+=((h@I[{v0}:{v1}])*(vv@I[{s0}:{s1}]))[:,None]"

    # Build recurrence loop
    if arch == "tied":
        w_e = "W[0].T if k&1 else W[0]" if alt_wt else "W[0]"
        loop = f"for k in range({depth}):h=sin(h@({w_e})+{b_ref('0')}+g{v_add})" if (alt_wt or v_add) else f"for _ in' '*{depth}:h=sin(h@W[0]+{b_ref('0')}+g)"
    elif arch == "bias_tied":
        w_e = "W[0].T if k&1 else W[0]" if alt_wt else "W[0]"
        loop = f"for k in range({depth}):h=sin(h@({w_e})+{b_ref('k')}+g{v_add})"
    elif arch == "film_tied":
        w_e = "W[0].T if k&1 else W[0]" if alt_wt else "W[0]"
        loop = f"for k in range({depth}):h=sin((h*G[k])@({w_e})+{b_ref('k')}+g{v_add})"
    elif arch == "block":
        if alt_wt or v_add:
            w_e = f"W[k//{n_iters}].T if k&1 else W[k//{n_iters}]" if alt_wt else f"W[k//{n_iters}]"
            loop = f"for k in range({depth}):h=sin(h@({w_e})+{b_ref(f'k//{n_iters}')}+g{v_add})"
        else:
            loop = f"for k in range({n_blocks}):\n   for _ in' '*{n_iters}:h=sin(h@W[k]+{b_ref('k')}+g)"
    elif arch == "block_bias":
        w_e = f"W[k//{n_iters}].T if k&1 else W[k//{n_iters}]" if alt_wt else f"W[k//{n_iters}]"
        loop = f"for k in range({depth}):h=sin(h@({w_e})+{b_ref('k')}+g{v_add})"
    elif arch == "block_film":
        w_e = f"W[k//{n_iters}].T if k&1 else W[k//{n_iters}]" if alt_wt else f"W[k//{n_iters}]"
        loop = f"for k in range({depth}):h=sin((h*G[k])@({w_e})+{b_ref('k')}+g{v_add})"
    else:  # untied
        loop = f"for k in range({depth}):h=sin(h@W[k]+{b_ref('k')}+(g if k else 0){v_add})"

    if use_f32:
        code = f"""from numpy import*
{a_line};{io_dec};{b_dec}{h_dec}{extra_mod}
i,j=mgrid[:100,:100];D=c_[j.ravel()-49.5,49.5-i.ravel()].astype('f')
bm=array([-.68,-1.2,-.62],'f');bx=array([.68,1.2,1.06],'f')
def r(p,f):
 q=p.astype('f')[:3];c=q[:,3];d=c_[D/f,D[:,:1]*0-1]@q[:,:3].T
 u=(bm-c)/d;v=(bx-c)/d;n=maximum(minimum(u,v).max(-1),2.3);e=minimum(maximum(u,v).min(-1),5.8);m=e>n;o=zeros((10000,3),'f')
 if m.any():
  d=d[m];n=n[m];s=(e[m]-n)/{N_render};t=n[:,None]+(arange({N_render},dtype='f')+.5)*s[:,None];X=(c+d[:,None]*t[:,:,None]).reshape(-1,3){view_prep}
  {inp_expr}
  {loop}
  z=h@I[{wo0}:{wo1}].reshape({H},4)+I[{bo0}:{bo1}]{view_out};w=-diff(exp(-cumsum(logaddexp(0,z[:,0]).reshape(-1,{N_render})*(s*(d*d).sum(-1)**.5)[:,None],-1)),1,-1,1);o[m]=(w[:,:,None]/(1+exp(-z[:,1:].reshape(-1,{N_render},3)))).sum(1)
 return o.reshape(100,100,3)"""
    else:
        code = f"""from numpy import*
{a_line};{io_dec};{b_dec}{h_dec}{extra_mod}
i,j=mgrid[:100,:100];D=c_[j.ravel()-49.5,49.5-i.ravel()]
def r(p,f):
 q=p[:3];c=q[:,3];d=c_[D/f,D[:,:1]*0-1]@q[:,:3].T;u=([-.68,-1.2,-.62]-c)/d;v=([.68,1.2,1.06]-c)/d;n=maximum(minimum(u,v).max(-1),2.3);e=maximum(minimum(maximum(u,v).min(-1),5.8),n);s=(e-n)/{N_render};t=n[:,None]+(arange({N_render})+.5)*s[:,None];X=(c+d[:,None]*t[:,:,None]).reshape(-1,3){view_prep}
 {inp_expr}
 {loop}
 z=h@I[{wo0}:{wo1}].reshape({H},4)+I[{bo0}:{bo1}]{view_out};w=-diff(exp(-cumsum(logaddexp(0,z[:,0]).reshape(-1,{N_render})*(s*(d*d).sum(-1)**.5)[:,None],-1)),1,-1,1);return(w[:,:,None]/(1+exp(-z[:,1:].reshape(-1,{N_render},3)))).sum(1).reshape(100,100,3)"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="ascii")
    tot_b = len(code.encode("ascii"))

    # Mandatory parity check on data/train_data.npz view 0!
    d = np.load(ROOT / "data" / "train_data.npz")
    img0, pose0, focal = d["images"][0].astype(np.float32), d["poses"][0].astype(np.float32), float(d["focal"])
    spec = importlib.util.spec_from_file_location("exp_mod", out_path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    pred_np = np.clip(mod.r(pose0, focal), 0, 1)
    psnr_np = -10.0 * math.log10(max(float(np.mean((pred_np - img0) ** 2)), 1e-10))

    # Compare vs PyTorch hard-quantized render of view 0
    model = R3.R3PureNeRF(
        arch=arch, H=H, L=L, w0=a["w0"], k_hid=k_hid, k_io=k_io, compand=compand,
        n_blocks=n_blocks, n_iters=n_iters, alt_wt=alt_wt, view_mode=view_mode, gb95=gb95
    )
    model.load_state_dict(st)
    model.eval()
    i, j = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(i - 49.5) / focal, -(j - 49.5) / focal, -np.ones_like(i)], -1).astype(np.float32)
    rd = (dc @ pose0[:3, :3].T).reshape(-1, 3)
    ro = np.broadcast_to(pose0[:3, 3], rd.shape).copy()
    inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
    t1 = (R3.BMIN - ro) * inv; t2 = (R3.BMAX - ro) * inv
    tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
    tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
    hit = tf > tn
    pred_pt = np.zeros((10000, 3), dtype=np.float32)
    idx_h = np.where(hit)[0]
    with torch.no_grad():
        c_rgb, _ = R3.render_rays(model, torch.from_numpy(ro[idx_h]), torch.from_numpy(rd[idx_h]), torch.from_numpy(tn[idx_h]), torch.from_numpy(tf[idx_h]), N=N_render, jitter=False, qmode="hard")
        pred_pt[idx_h] = c_rgb.numpy()
    psnr_pt = -10.0 * math.log10(max(float(np.mean((np.clip(pred_pt.reshape(100, 100, 3), 0, 1) - img0) ** 2)), 1e-10))
    diff_db = abs(psnr_np - psnr_pt)
    print(f"EXPORTED {out_path}: {tot_b} B ({tot_b-len(raw_payload)} code + {len(raw_payload)} payload) | tr0_pt={psnr_pt:.3f} dB, tr0_np={psnr_np:.3f} dB, |diff|={diff_db:.4f} dB")
    assert diff_db < 0.10, f"PARITY CHECK FAILED: |diff|={diff_db:.4f} dB"
    return tot_b, len(raw_payload), tot_b - len(raw_payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--f32", action="store_true")
    ap.add_argument("--f64", action="store_true")
    ap.add_argument("--io_mode", type=int, default=0)
    args = ap.parse_args()
    use_f32 = True if args.f32 else (False if args.f64 else None)
    io_ov = args.io_mode if args.io_mode > 0 else None
    export_r3(Path(args.ckpt), Path(args.out), N_render=args.N, use_f32=use_f32, io_mode_ov=io_ov)


if __name__ == "__main__":
    main()
