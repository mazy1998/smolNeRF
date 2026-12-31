#!/usr/bin/env python3
"""Round 5 Zero-Symmetry Golfed Exporter (untied + hashed/balanced, L=3/4, density + NeuS, mixed-IO).

Upgrades over export_r4.py:
  - Supports L=3 and L=4 unrolled + hash_mode="balanced"
  - Supports --mixed_io (moves RGB cols Wout[:,1:] & V to 95-level 1 B/w row block inside B: -0.002 dB for -140..-280 B!)
  - Uses refined rans95.py tau grid (0 extra bytes, -46 B on Studio!)
  - Tighter golfed grid/box/NeuS expressions (still 100% printable ASCII, zero abs(, zero warnings!)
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
sys.path.insert(0, str(ROOT / "experiments" / "r4_arch"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rans95 as RC
import train_r5 as T5

CTR_NP = np.array([0.0, 0.0, 0.22], dtype=np.float32)
RAD_NP = np.array([0.68, 1.20, 0.84], dtype=np.float32)
BMIN = np.array([-0.68, -1.20, -0.62], dtype=np.float32)
BMAX = np.array([ 0.68,  1.20,  1.06], dtype=np.float32)
CENTER = 49.5


def fmt_f(v: float, prec: int = 4) -> str:
    s = f"{v:.{prec}g}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def quant_sym(arr: np.ndarray, levels: int, scale: float | None = None) -> tuple[np.ndarray, float]:
    w = arr.astype(np.float32)
    if scale is None:
        scale = float(max(np.abs(w).max(), 0.05) * 1.001)
    q = np.clip(np.round((np.clip(w, -scale, scale) / scale + 1.0) * ((levels - 1) * 0.5)), 0, levels - 1).astype(np.int64)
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
            c = int(f[i]) * 925 + int(f[i + 1])
            out.extend([c // 9025 + 32, (c // 95) % 95 + 32, c % 95 + 32])
    else:
        raise ValueError(io_mode)
    return bytes(out)


def pack_fixed_k49(q: np.ndarray) -> bytes:
    f = q.reshape(-1)
    rem = (-len(f)) % 7
    if rem:
        f = np.concatenate([f, np.full(rem, 24, np.int64)])
    out = bytearray()
    for i in range(0, len(f), 7):
        val = 0
        for j in range(7):
            val = val * 49 + int(f[i + j])
        digs = [0] * 6
        for j in range(5, -1, -1):
            digs[j] = val % 95 + 32
            val //= 95
        out.extend(digs)
    return bytes(out)


def verify_parity(
    py_path: Path, ck: dict, st: dict, N_render: int,
    beta_mult: float = 1.0, sdf_bias: float = 0.0,
) -> float:
    d = np.load(ROOT / "data" / "train_data.npz")
    img0 = d["images"][0].astype(np.float32)
    pose0 = d["poses"][0].astype(np.float32)
    focal = float(d["focal"])

    a = ck["args"]
    model = T5.R4NeRF(
        arch=a["arch"], H=int(a["H"]), L=int(a["L"]), w0=float(a.get("w0", 20.0)),
        act=a.get("act", "siren"), render_head=a.get("render_head", "density"),
        k_hid=int(a.get("k_hid", 49)), k_io=int(a.get("k_io", 925)),
        view_mode=a.get("view_mode", "none"), hash_K=int(a.get("hash_K", 1100)),
        hash_mode=a.get("hash_mode", "standard"),
    ).cpu()
    model.load_state_dict(st)
    if model.log_beta is not None and beta_mult != 1.0:
        with torch.no_grad():
            model.log_beta.add_(math.log(beta_mult))
    if sdf_bias != 0.0:
        with torch.no_grad():
            model.bout.w[0].add_(sdf_bias)
    model.eval()

    i0, j0 = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(i0 - CENTER) / focal, -(j0 - CENTER) / focal, -np.ones_like(i0)], -1).astype(np.float32)
    rd = (dc @ pose0[:3, :3].T).reshape(-1, 3)
    ro = np.broadcast_to(pose0[:3, 3], rd.shape).copy()
    inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
    t1 = (BMIN - ro) * inv; t2 = (BMAX - ro) * inv
    tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
    tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
    hit = tf > tn
    ref = np.zeros((10000, 3), dtype=np.float32)
    idx = np.where(hit)[0]
    with torch.no_grad():
        cr, _ = T5.render_rays(
            model, torch.from_numpy(ro[idx]), torch.from_numpy(rd[idx]),
            torch.from_numpy(tn[idx]), torch.from_numpy(tf[idx]),
            N=N_render, jitter=False, qmode="hard",
        )
        ref[idx] = cr.numpy()
    ref = np.clip(ref, 0.0, 1.0).reshape(100, 100, 3)

    spec = importlib.util.spec_from_file_location("sub_mod_r5", str(py_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    exp_out = np.asarray(mod.r(pose0.copy(), focal), dtype=np.float32)
    assert exp_out.shape == (100, 100, 3), f"Bad shape {exp_out.shape}"
    assert np.all(np.isfinite(exp_out)), "Non-finite output!"
    exp_out = np.clip(exp_out, 0.0, 1.0)

    psnr_ref = -10.0 * math.log10(max(float(np.mean((ref - img0) ** 2)), 1e-10))
    psnr_exp = -10.0 * math.log10(max(float(np.mean((exp_out - img0) ** 2)), 1e-10))
    max_diff = float(np.max(np.abs(exp_out - ref)))
    diff_db = abs(psnr_exp - psnr_ref)
    print(f"  PARITY view0: torch_q={psnr_ref:.3f} dB | export={psnr_exp:.3f} dB | |diff|={diff_db:.4f} dB | max_px_diff={max_diff:.4f}")
    return diff_db


def _build_code(
    st: dict, a: dict, io_mode: int, N_render: int, M: int,
    k_hid: int, codec: str, mixed_io: bool, beta_mult: float, sdf_bias: float,
) -> tuple[str, int, int, int, str]:
    arch = a["arch"]
    hash_mode = a.get("hash_mode", "standard")
    render_head = a.get("render_head", "density")
    H = int(a["H"]); L = int(a["L"])
    K = int(a.get("hash_K", 1100))
    view_mode = a.get("view_mode", "full")
    use_view_io = view_mode == "full"
    use_view_hash = (arch == "hashed" and view_mode == "hashed")

    # Fold (x - ctr) / rad into A, b0 (b0 stays in high-prec IO stream!)
    A_np = st["A.w"].cpu().numpy().astype(np.float32) / RAD_NP[:, None]
    b0_np = st["b0.w"].cpu().numpy().astype(np.float32) - CTR_NP @ A_np
    Wo_np = st["Wout.w"].cpu().numpy().astype(np.float32)
    bo_np = st["bout.w"].cpu().numpy().astype(np.float32).copy()
    if sdf_bias != 0.0:
        bo_np[0] += sdf_bias
    bs_np = [st[f"bs.{k}.w"].cpu().numpy().astype(np.float32) for k in range(L)]

    n_wt = 1 if arch == "hashed" else L
    Ws_np = [st[f"Ws.{k}.w"].cpu().numpy().astype(np.float32) for k in range(n_wt)]
    Ws_sc = [float(st[f"Ws.{k}.scale"].item()) if bool(st[f"Ws.{k}.fixed_scale"].item()) else None for k in range(n_wt)]

    # 1. IO stream (high precision: 925 or 9025) & B stream (95-level 1 B/w)
    io_arrs = [A_np, b0_np]
    io_slices = {"A": (0, A_np.size), "b0": (A_np.size, A_np.size + b0_np.size)}
    cur = A_np.size + b0_np.size

    b_arrs = list(bs_np)
    b_lens = [H] * L
    b_names = [f"b{k}" for k in range(L)]

    if mixed_io:
        # Wout[:, 0] stays in I; Wout[:, 1:].T (3, H) & [V (3, H)] move to 95-level B!
        wsig = Wo_np[:, 0]
        io_arrs.extend([wsig, bo_np])
        io_slices["Wsig"] = (cur, cur + wsig.size); cur += wsig.size
        io_slices["bo"] = (cur, cur + bo_np.size); cur += bo_np.size

        b_arrs.append(Wo_np[:, 1:].T.copy())  # (3, H) -> B[L:L+3]
        b_lens.append(3 * H); b_names.append("rgb")
        if use_view_io:
            V_np = st["V.w"].cpu().numpy().astype(np.float32)
            b_arrs.append(V_np)  # (3, H) -> B[L+3:L+6]
            b_lens.append(3 * H); b_names.append("v")
    else:
        if use_view_io:
            V_np = st["V.w"].cpu().numpy().astype(np.float32)
            io_arrs.append(V_np); io_slices["V"] = (cur, cur + V_np.size); cur += V_np.size
        io_arrs.extend([Wo_np, bo_np])
        io_slices["Wo"] = (cur, cur + Wo_np.size); cur += Wo_np.size
        io_slices["bo"] = (cur, cur + bo_np.size); cur += bo_np.size

    io_qs, io_scales, io_lens = [], [], []
    for arr in io_arrs:
        q, s = quant_sym(arr, io_mode)
        io_qs.append(q.ravel()); io_scales.append(s); io_lens.append(int(arr.size))
    io_flat = np.concatenate(io_qs)
    io_bytes = pack_io(io_flat, io_mode)
    n_io_w = len(io_flat); n_io_b = len(io_bytes)

    b_qs, b_scales = [], []
    for arr in b_arrs:
        q, s = quant_sym(arr, 95)
        b_qs.append(q.ravel()); b_scales.append(s)
    b_flat = np.concatenate(b_qs)
    b_bytes = bytes(int(v) + 32 for v in b_flat)
    n_b = len(b_flat)

    # 3. Hidden weights
    h_qs, h_scales = [], []
    for arr, ov in zip(Ws_np, Ws_sc):
        q, s = quant_sym(arr, k_hid, scale=ov)
        h_qs.append(q.ravel()); h_scales.append(s)
    h_flat = np.concatenate(h_qs)
    n_h = len(h_flat)

    b_off = n_io_b
    h_off = n_io_b + n_b
    half_h = (k_hid - 1) / 2.0

    # 4. Encode hidden stream (rANS95 or fixed-k)
    if codec == "rans":
        h_enc, tau, dist, F_tab, C_tab = RC.encode_best_tau(h_flat, k_hid, M=M)
        dec_chk = RC.rans95_decode(h_enc, n_h, F_tab, C_tab, M=M)
        assert np.array_equal(h_flat, dec_chk), "rANS95 round-trip mismatch!"
        u_expr = f"linspace(-1,1,{k_hid})"
        if dist == "laplace":
            pmf_expr = f"exp(-maximum({u_expr},-{u_expr})/{fmt_f(tau)})"
        else:
            pmf_expr = f"exp(-.5*({u_expr}/{fmt_f(tau)})**2)"
        codec_lines = (
            f"q={pmf_expr};q*={M-k_hid}/q.sum();F=int_(q)+1;"
            f"F[argsort(F-1-q)[:{M}-F.sum()]]+=1;C=r_[0,cumsum(F[:-1])]\n"
            f"s=a[{h_off}:].tolist();S=[];p=x=0;n=len(s)\n"
            f"for k in range({n_h}):\n"
            f" while x<{M} and p<n:x=x*95+s[p];p+=1\n"
            f" r_=x%{M};j=searchsorted(C,r_,'right')-1;S+=[j];x=x//{M}*int(F[j])+r_-int(C[j])\n"
            f"S=array(S)"
        )
        codec_desc = f"rANS95({dist},tau={tau})"
    elif codec == "fixed":
        if k_hid == 49:
            h_enc = pack_fixed_k49(h_flat)
            codec_lines = (
                f"v=a[{h_off}:].reshape(-1,6)@(95**arange(5,-1,-1));"
                f"S=((v[:,None]//(49**arange(6,-1,-1)))%49).ravel()[:{n_h}]"
            )
            codec_desc = "fixed_k49"
        elif k_hid == 95:
            h_enc = bytes(int(v) + 32 for v in h_flat)
            codec_lines = f"S=a[{h_off}:]"
            codec_desc = "fixed_k95"
        else:
            raise ValueError(f"fixed codec supports k_hid in (49,95), got {k_hid}")
    else:
        raise ValueError(codec)

    full_raw = io_bytes + b_bytes + h_enc
    lit_expr, _ = RC.sanitize_literal(full_raw)

    io_sc_s = ",".join(fmt_f(s, 4) for s in io_scales)
    io_ln_s = ",".join(str(x) for x in io_lens)
    b_sc_s = ",".join(fmt_f(s, 3) for s in b_scales)
    h_sc_s = ",".join(fmt_f(s, 4) for s in h_scales)

    if io_mode == 9025:
        io_dec = f"I=((a[:{n_io_b}:2]*95+a[1:{n_io_b}:2])/4512-1)*repeat([{io_sc_s}],[{io_ln_s}])"
    else:
        io_dec = f"v=a[:{n_io_b}].reshape(-1,3)@[9025,95,1];I=(c_[v//925,v%925].ravel()[:{n_io_w}]/462-1)*repeat([{io_sc_s}],[{io_ln_s}])"

    if all(x == H for x in b_lens):
        b_rep = f"repeat([{b_sc_s}],{H})"
    else:
        b_rep = f"repeat([{b_sc_s}],[{','.join(str(x) for x in b_lens)}])"
    b_dec = f"B=((a[{b_off}:{h_off}]/47-1)*{b_rep}).reshape(-1,{H}).astype('f')"

    if arch == "hashed":
        if hash_mode == "balanced":
            K_l = K // L
            n_sq = H * H
            w_line = (
                f"j=arange({n_sq});"
                f"W=array([((S[((j*7919+104729*(l+1))%{n_sq})%{K_l}+l*{K_l}]/{half_h:g}-1)*{h_sc_s}*((j*2654435761+l*40503>>16&1)*2-1)).reshape({H},{H})for l in range({L})],'f')"
            )
        else:
            n_w = L * H * H
            n_virt = n_w + (3 * H if use_view_hash else 0)
            if use_view_hash:
                w_line = (
                    f"i_=arange({n_virt});v_=((S[(i_*7919+104729)%{K}]/{half_h:g}-1)*{h_sc_s}*((i_*2654435761>>16&1)*2-1)).astype('f');"
                    f"W=v_[:{n_w}].reshape({L},{H},{H});V=v_[{n_w}:].reshape(3,{H})"
                )
            else:
                w_line = (
                    f"i_=arange({n_w});"
                    f"W=((S[(i_*7919+104729)%{K}]/{half_h:g}-1)*{h_sc_s}*((i_*2654435761>>16&1)*2-1)).reshape({L},{H},{H}).astype('f')"
                )
    else:
        w_line = f"W=((S/{half_h:g}-1)*repeat([{h_sc_s}],{H*H})).reshape({L},{H},{H}).astype('f')"

    b0_s, b0_e = io_slices["b0"]
    bo0, bo1 = io_slices["bo"]
    if use_view_io:
        if mixed_io:
            v_expr = f"repeat((d/linalg.norm(d,2,-1,1))@B[{L+3}:{L+6}],{N_render},0)"
        else:
            v0, v1 = io_slices["V"]
            v_expr = f"repeat((d/linalg.norm(d,2,-1,1))@I[{v0}:{v1}].reshape(3,{H}),{N_render},0)"
    elif use_view_hash:
        v_expr = f"repeat((d/linalg.norm(d,2,-1,1))@V,{N_render},0)"
    else:
        v_expr = ""

    if L == 3:
        v_tail = f"+{v_expr}" if v_expr else ""
        mlp_line = f"h=sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g{v_tail})"
    elif L == 4:
        v_tail = f"+{v_expr}" if v_expr else ""
        mlp_line = f"h=sin(sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)@W[3]+B[3]+g{v_tail})"
    else:
        v_tail = f"+({v_expr}if k=={L-1} else 0)" if v_expr else ""
        mlp_line = f"h=g\n  for k in range({L}):h=sin(h@W[k]+B[k]+(g if k else 0){v_tail})"

    if render_head == "neus":
        beta_val = float(math.exp(min(float(st["log_beta"].item()), math.log(90.0)))) * beta_mult
        beta_s = fmt_f(beta_val * 0.5, 4)
        t_setup = f"X=(c+d[:,None]*(n[:,None]+(arange({N_render})+.5)*(e[m]-n)[:,None]/{N_render})[:,:,None]).reshape(-1,3)"
        if mixed_io:
            ws0, ws1 = io_slices["Wsig"]
            out_line = (
                f"f_=.5+.5*tanh({beta_s}*(h@I[{ws0}:{ws1}]+I[{bo0}]).reshape(-1,{N_render}));"
                f"y_=(f_-c_[f_[:,1:],f_[:,:1]*0+1]).clip(0)/(f_+1e-5);"
                f"w=-diff(cumprod(1-y_,-1),1,-1,1);"
                f"o[m]=(w[:,:,None]/(1+exp(-(h@B[{L}:{L+3}].T+I[{bo0+1}:{bo1}]).reshape(-1,{N_render},3)))).sum(1)"
            )
        else:
            wo0, wo1 = io_slices["Wo"]
            out_line = (
                f"z=h@I[{wo0}:{wo1}].reshape({H},4)+I[{bo0}:{bo1}];"
                f"f_=.5+.5*tanh({beta_s}*z[:,0].reshape(-1,{N_render}));"
                f"y_=(f_-c_[f_[:,1:],f_[:,:1]*0+1]).clip(0)/(f_+1e-5);"
                f"w=-diff(cumprod(1-y_,-1),1,-1,1);"
                f"o[m]=(w[:,:,None]/(1+exp(-z[:,1:].reshape(-1,{N_render},3)))).sum(1)"
            )
    else:
        t_setup = f"s=(e[m]-n)/{N_render};t=n[:,None]+(arange({N_render})+.5)*s[:,None];X=(c+d[:,None]*t[:,:,None]).reshape(-1,3)"
        if mixed_io:
            ws0, ws1 = io_slices["Wsig"]
            out_line = (
                f"w=-diff(exp(-cumsum(logaddexp(0,h@I[{ws0}:{ws1}]+I[{bo0}]).reshape(-1,{N_render})*(s*(d*d).sum(-1)**.5)[:,None],-1)),1,-1,1);"
                f"o[m]=(w[:,:,None]/(1+exp(-(h@B[{L}:{L+3}].T+I[{bo0+1}:{bo1}]).reshape(-1,{N_render},3)))).sum(1)"
            )
        else:
            wo0, wo1 = io_slices["Wo"]
            out_line = (
                f"z=h@I[{wo0}:{wo1}].reshape({H},4)+I[{bo0}:{bo1}];"
                f"w=-diff(exp(-cumsum(logaddexp(0,z[:,0]).reshape(-1,{N_render})*(s*(d*d).sum(-1)**.5)[:,None],-1)),1,-1,1);"
                f"o[m]=(w[:,:,None]/(1+exp(-z[:,1:].reshape(-1,{N_render},3)))).sum(1)"
            )

    code = f"""from numpy import*
a=r_[*{lit_expr}]-32
{io_dec};{b_dec};I=I.astype('f')
{codec_lines}
{w_line}
x,y=mgrid[-49.5:50,-49.5:50];D=c_[y.ravel(),-x.ravel()].astype('f')
b=array([[-.68,-1.2,-.62],[.68,1.2,1.06]],'f')
def r(p,f):
 *R,c=p.astype('f')[:3].T;d=c_[D/f,D[:,:1]*0-1]@R
 t=(b[:,None]-c)/d;n=t.min(0).max(-1).clip(2.3);e=t.max(0).min(-1).clip(None,5.8);m=e>n;o=D[:,[0,0,0]]*0
 if m.any():
  d=d[m];n=n[m];{t_setup}
  g=sin(X@I[:{3*H}].reshape(3,{H})+I[{b0_s}:{b0_e}])
  {mlp_line}
  {out_line}
 return o.reshape(100,100,3)"""

    fixed_h_b = math.ceil(n_h * (math.log2(k_hid) / math.log2(95)))
    return code, len(full_raw), fixed_h_b, len(h_enc), codec_desc


def export_r5(
    ckpt_path: Path,
    out_path: Path,
    io_mode: int = 925,
    N_render: int = 64,
    M: int = 4096,
    k_hid_ov: int = 0,
    codec: str = "auto",
    mixed_io: bool = True,
    use_final_ema: bool = False,
    beta_mult: float = 1.0,
    sdf_bias: float = 0.0,
    skip_parity: bool = False,
) -> tuple[int, float]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if use_final_ema and "final_ema_state" in ck:
        st = ck["final_ema_state"]; st_lbl = "final_ema"
    else:
        st = ck["state"]; st_lbl = "best_q"
    a = ck["args"]
    k_hid = int(k_hid_ov if k_hid_ov > 0 else a.get("k_hid", 49))
    cands = (("fixed", "rans") if k_hid in (49, 95) else ("rans",)) if codec == "auto" else (codec,)

    best = None
    for c_name in cands:
        cand = _build_code(st, a, io_mode, N_render, M, k_hid, c_name, mixed_io, beta_mult, sdf_bias)
        if best is None or len(cand[0].encode("ascii")) < len(best[0].encode("ascii")):
            best = cand
    assert best is not None
    code, pay_b, fixed_h_b, enc_h_b, codec_desc = best

    assert "abs(" not in code, "Unexpected literal `abs(` in exported code!"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="ascii")
    tot_b = len(code.encode("ascii"))
    print(
        f"EXPORTED {out_path} [{st_lbl}]: {tot_b} B ({tot_b-pay_b} code + {pay_b} payload) "
        f"| {a['arch']}({a.get('hash_mode','std')})+{a.get('render_head','density')} H={a['H']} L={a['L']} "
        f"v={a.get('view_mode','none')} mio={int(mixed_io)} k={k_hid} {codec_desc} "
        f"| hid: {fixed_h_b} -> {enc_h_b} B ({(1-enc_h_b/max(fixed_h_b,1))*100:+.1f}%)"
    )
    diff_db = 0.0
    if not skip_parity:
        diff_db = verify_parity(out_path, ck, st, N_render=N_render, beta_mult=beta_mult, sdf_bias=sdf_bias)
    return tot_b, diff_db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--io_mode", type=int, default=925, choices=[9025, 925])
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--M", type=int, default=4096)
    ap.add_argument("--k_hid", type=int, default=0)
    ap.add_argument("--codec", choices=["auto", "rans", "fixed"], default="auto")
    ap.add_argument("--mixed_io", action="store_true")
    ap.add_argument("--no_mixed_io", action="store_true")
    ap.add_argument("--use_final_ema", action="store_true")
    ap.add_argument("--beta_mult", type=float, default=1.0)
    ap.add_argument("--sdf_bias", type=float, default=0.0)
    ap.add_argument("--skip_parity", action="store_true")
    args = ap.parse_args()
    export_r5(
        Path(args.ckpt), Path(args.out), io_mode=args.io_mode, N_render=args.N,
        M=args.M, k_hid_ov=args.k_hid, codec=args.codec, mixed_io=(not args.no_mixed_io),
        use_final_ema=args.use_final_ema, beta_mult=args.beta_mult, sdf_bias=args.sdf_bias,
        skip_parity=args.skip_parity,
    )


if __name__ == "__main__":
    main()
