#!/usr/bin/env python3
"""Round 8 Exporter: Supports Spike-and-Slab / GenGauss rANS95/96 + Untied/Hashed L=3,4.

Features:
  - Automatic best-of base-95 vs base-96 (literal '\\n' as 96th ASCII symbol)
  - Supports tie-free gauss / gengaus_0.5 / gengaus_0.35 + optional zero spike F[mid]+=boost
  - Supports fixed_k49 for HashedNet when smaller than rANS
  - Supports untied (L=3,4) and hashed (L=3,4, cam_gain)
  - Mandatory eval.audit_source + literal round-trip + view-0 parity verification!
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "r6_finale"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval as E  # noqa: E402
import codec_r8 as C8  # noqa: E402
import export_r6 as E6  # noqa: E402
import train_r6 as T6  # noqa: E402


def verify_parity_r8(py_path: Path, ck: dict, st: dict, N_render: int = 64) -> tuple[float, float, float]:
    d = np.load(ROOT / "data" / "train_data.npz")
    img0 = d["images"][0].astype(np.float32)
    pose0 = d["poses"][0].astype(np.float32)
    focal = float(d["focal"])

    a = ck["args"]
    model = T6.R4NeRF(
        arch=a["arch"], H=int(a["H"]), L=int(a["L"]), w0=float(a.get("w0", 20.0)),
        act=a.get("act", "siren"), render_head="neus",
        k_hid=int(a.get("k_hid", 49)), k_io=int(a.get("k_io", 9025)),
        view_mode=a.get("view_mode", "full"), hash_K=int(a.get("hash_K", 1036)),
        hash_mode=a.get("hash_mode", "standard"), cam_gain=bool(a.get("cam_gain", False)),
    ).cpu()
    model.load_state_dict(st)
    model.eval()

    i0, j0 = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(i0 - E6.CENTER) / focal, -(j0 - E6.CENTER) / focal, -np.ones_like(i0)], -1).astype(np.float32)
    rd = (dc @ pose0[:3, :3].T).reshape(-1, 3)
    ro = np.broadcast_to(pose0[:3, 3], rd.shape).copy()
    inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
    t1 = (E6.BMIN - ro) * inv
    t2 = (E6.BMAX - ro) * inv
    tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
    tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
    idx = np.where(tf > tn)[0]
    ref = np.zeros((10000, 3), dtype=np.float32)
    with torch.no_grad():
        cr, _ = T6.render_rays(
            model, torch.from_numpy(ro[idx]), torch.from_numpy(rd[idx]),
            torch.from_numpy(tn[idx]), torch.from_numpy(tf[idx]),
            N=N_render, jitter=False, qmode="hard",
        )
        ref[idx] = cr.numpy()
    ref = np.clip(ref, 0.0, 1.0).reshape(100, 100, 3)

    spec = importlib.util.spec_from_file_location("sub_mod_r8", str(py_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t0 = time.perf_counter()
    exp_out = np.asarray(mod.r(pose0.copy(), focal), dtype=np.float32)
    ms = (time.perf_counter() - t0) * 1000.0
    assert exp_out.shape == (100, 100, 3) and np.all(np.isfinite(exp_out))
    exp_out = np.clip(exp_out, 0.0, 1.0)

    psnr_ref = -10.0 * math.log10(max(float(np.mean((ref - img0) ** 2)), 1e-10))
    psnr_exp = -10.0 * math.log10(max(float(np.mean((exp_out - img0) ** 2)), 1e-10))
    diff_db = abs(psnr_exp - psnr_ref)
    max_px = float(np.max(np.abs(exp_out - ref)))
    print(f"  PARITY view0: torch_q={psnr_ref:.3f} dB | export={psnr_exp:.3f} dB | |diff|={diff_db:.4f} dB | max_px={max_px:.4f} | {ms:.0f} ms/fr")
    return diff_db, max_px, ms


def build_code_r8(
    st: dict,
    a: dict,
    io_mode: int = 9025,
    N_render: int = 64,
    codec: str = "auto",
    drop_mask: bool = True,
    allow_base96: bool = True,
) -> tuple[str, dict]:
    arch = a["arch"]
    H = int(a["H"])
    L = int(a["L"])
    k_hid = int(a.get("k_hid", 49))
    K = int(a.get("hash_K", 1036))
    hash_mode = a.get("hash_mode", "standard")
    view_mode = a.get("view_mode", "full")
    use_view_io = view_mode == "full"

    A_np = st["A.w"].cpu().numpy().astype(np.float32) / E6.RAD_NP[:, None]
    b0_np = st["b0.w"].cpu().numpy().astype(np.float32) - E6.CTR_NP @ A_np
    Wo_np = st["Wout.w"].cpu().numpy().astype(np.float32)
    bo_np = st["bout.w"].cpu().numpy().astype(np.float32).copy()
    bs_np = [st[f"bs.{k}.w"].cpu().numpy().astype(np.float32) for k in range(L)]

    n_wt = 1 if arch == "hashed" else L
    Ws_np = [st[f"Ws.{k}.w"].cpu().numpy().astype(np.float32) for k in range(n_wt)]
    Ws_sc = [float(st[f"Ws.{k}.scale"].item()) if bool(st[f"Ws.{k}.fixed_scale"].item()) else None for k in range(n_wt)]

    # Mixed 9025 I/O stream (A, b0, Wsig, bo) + 95-level B stream (bs, Wrgb, V)
    io_arrs = [A_np, b0_np, Wo_np[:, 0], bo_np]
    io_qs, io_scales, io_lens = [], [], []
    for arr in io_arrs:
        q, s = E6.quant_sym(arr, io_mode)
        io_qs.append(q.ravel())
        io_scales.append(s)
        io_lens.append(int(arr.size))
    io_bytes = E6.pack_io(np.concatenate(io_qs), io_mode)
    n_io_w = sum(io_lens)
    n_io_b = len(io_bytes)

    b_arrs = list(bs_np) + [Wo_np[:, 1:].T.copy()]
    b_lens = [H] * L + [3 * H]
    if use_view_io:
        b_arrs.append(st["V.w"].cpu().numpy().astype(np.float32))
        b_lens.append(3 * H)
    b_qs, b_scales = [], []
    for arr in b_arrs:
        q, s = E6.quant_sym(arr, 95)
        b_qs.append(q.ravel())
        b_scales.append(s)
    b_flat = np.concatenate(b_qs)
    b_bytes = bytes(int(v) + 32 for v in b_flat)
    n_b = len(b_flat)
    b_off = n_io_b
    h_off = n_io_b + n_b

    h_qs, h_scales = [], []
    for arr, ov in zip(Ws_np, Ws_sc):
        q, s = E6.quant_sym(arr, k_hid, scale=ov)
        h_qs.append(q.ravel())
        h_scales.append(s)
    h_flat = np.concatenate(h_qs)
    n_h = len(h_flat)
    half_h = (k_hid - 1) / 2.0

    # Assemble candidate codecs
    modes = []
    if codec in ("auto", "fixed") and k_hid == 49:
        modes.append("fixed")
    if codec in ("auto", "rans"):
        modes.append("rans95")
        if allow_base96:
            modes.append("rans96")

    best_code = None
    best_meta = None
    b0_s = 3 * H
    b0_e = 4 * H
    ws0 = 4 * H
    ws1 = 5 * H
    bo0 = 5 * H
    bo1 = 5 * H + 4
    beta_val = float(math.exp(min(float(st["log_beta"].item()), math.log(90.0))))
    beta_s = E6.fmt_f(beta_val * 0.5, 4)

    io_sc_s = ",".join(E6.fmt_f(s, 4) for s in io_scales)
    io_ln_s = ",".join(str(x) for x in io_lens)
    b_sc_s = ",".join(E6.fmt_f(s, 3) for s in b_scales)
    h_sc_s = ",".join(E6.fmt_f(s, 4) for s in h_scales)

    if io_mode == 9025:
        io_dec = f"I=((a[:{n_io_b}:2]*95+a[1:{n_io_b}:2])/4512-1)*repeat([{io_sc_s}],[{io_ln_s}])"
    else:
        io_dec = f"v=a[:{n_io_b}].reshape(-1,3)@[9025,95,1];I=(c_[v//925,v%925].ravel()[:{n_io_w}]/462-1)*repeat([{io_sc_s}],[{io_ln_s}])"
    b_dec = f"B=((a[{b_off}:{h_off}]/47-1)*repeat([{b_sc_s}],[{','.join(str(x) for x in b_lens)}])).reshape(-1,{H}).astype('f')"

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
            w_line = (
                f"i_=arange({n_w});"
                f"W=((S[(i_*7919+104729)%{K}]/{half_h:g}-1)*{h_sc_s}*((i_*2654435761>>16&1)*2-1)).reshape({L},{H},{H}).astype('f')"
            )
    else:
        w_line = f"W=((S/{half_h:g}-1)*repeat([{h_sc_s}],{H*H})).reshape({L},{H},{H}).astype('f')"

    if use_view_io:
        v_btf_prep = f";V=(d/linalg.norm(d,2,-1,1))@B[{L+3}:{L+6}]"
        v_btf_add = "+V"
    else:
        v_btf_prep = ""
        v_btf_add = ""

    if L == 3:
        mlp_btf = f"h=sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g{v_btf_add})"
    elif L == 4:
        mlp_btf = f"h=sin(sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)@W[3]+B[3]+g{v_btf_add})"
    else:
        v_tail = f"+(V if k=={L-1} else 0)" if use_view_io else ""
        mlp_btf = f"h=g\n  for k in range({L}):h=sin(h@W[k]+B[k]+(g if k else 0){v_tail})"

    if "S" in st and bool(a.get("cam_gain", False)):
        sv = st["S"].cpu().numpy().astype(np.float32)
        ret_line = f"return o.reshape(100,100,3)*(1+c@[{E6.fmt_f(sv[0],3)},{E6.fmt_f(sv[1],3)},{E6.fmt_f(sv[2],3)}])"
    else:
        ret_line = "return o.reshape(100,100,3)"

    if drop_mask:
        r_body = f"""def r(p,f):
 *R,c=p.astype('f')[:3].T;d=c_[D/f,D[:,:1]*0-1]@R
 t=(b[:,None]-c)/d;n=t.min(0).max(-1).clip(2.3,5.8);e=t.max(0).min(-1).clip(n,5.8);o=0;u=2.00002{v_btf_prep}
 for k in r_[{N_render-0.5:g}:0:-1]/{N_render}:
  g=sin((c+d*(n+(e-n)*k)[:,None])@I[:{3*H}].reshape(3,{H})+I[{b0_s}:{b0_e}])
  {mlp_btf}
  v=tanh({beta_s}*(h@I[{ws0}:{ws1}]+I[{bo0}]))+1.00002;E=minimum(1,u/v)[:,None];u=v;o=o*E+(1-E)/(1+exp(-(h@B[{L}:{L+3}].T+I[{bo0+1}:{bo1}])))
 {ret_line}"""
    else:
        r_body = f"""def r(p,f):
 *R,c=p.astype('f')[:3].T;d=c_[D/f,D[:,:1]*0-1]@R
 t=(b[:,None]-c)/d;n=t.min(0).max(-1).clip(2.3);e=t.max(0).min(-1).clip(None,5.8);m=e>n;o=D[:,[0,0,0]]*0
 if m.any():
  d=d[m];n=n[m];e=e[m];q=0;u=2.00002{v_btf_prep}
  for k in r_[{N_render-0.5:g}:0:-1]/{N_render}:
   g=sin((c+d*(n+(e-n)*k)[:,None])@I[:{3*H}].reshape(3,{H})+I[{b0_s}:{b0_e}])
   {mlp_btf}
   v=tanh({beta_s}*(h@I[{ws0}:{ws1}]+I[{bo0}]))+1.00002;E=minimum(1,u/v)[:,None];u=v;q=q*E+(1-E)/(1+exp(-(h@B[{L}:{L+3}].T+I[{bo0+1}:{bo1}])))
  o[m]=q
 {ret_line}"""

    h_bits = C8.shannon_entropy(h_flat, k_hid)
    zero_pct = 100.0 * float(np.mean(h_flat == (k_hid // 2)))

    for m in modes:
        if m == "fixed":
            h_enc = E6.pack_fixed_k49(h_flat)
            a_expr = "a=r_[*{lit}]-32"
            codec_lines = (
                f"v=a[{h_off}:].reshape(-1,6)@(95**arange(5,-1,-1));"
                f"S=((v[:,None]//(49**arange(6,-1,-1)))%49).ravel()[:{n_h}]"
            )
            desc = "fixed_k49"
            meta = {"codec": "fixed_k49", "base": 95, "dist": "-", "tau": 0.0, "boost": 0}
        else:
            base = 96 if m == "rans96" else 95
            res = C8.encode_best_r8(h_flat, k_hid, base=base, allow_spike=True)
            h_enc = res["enc"]
            a_expr = "a=(r_[*{lit}]-32)%117" if base == 96 else "a=r_[*{lit}]-32"
            codec_lines = (
                f"{res['pmf_expr']};C=r_[0,cumsum(F[:-1])];M=int(F.sum())\n"
                f"s=a[{h_off}:].tolist();S=[];p=x=0;n=len(s)\n"
                f"for k in range({n_h}):\n"
                f" while x<M and p<n:x=x*{base}+s[p];p+=1\n"
                f" t_=x%M;j=searchsorted(C,t_,'right')-1;S+=[j];x=x//M*int(F[j])+t_-int(C[j])\n"
                f"S=array(S)"
            )
            desc = f"rANS{base}({res['dist']},t={res['tau']},b={res['boost']})"
            meta = {
                "codec": desc, "base": base, "dist": res["dist"],
                "tau": res["tau"], "boost": res["boost"],
            }

        full_raw = io_bytes + b_bytes + h_enc
        lit = C8.sanitize_literal(full_raw)
        a_line = a_expr.format(lit=lit)
        code = f"""from numpy import*
{a_line}
{io_dec};{b_dec};I=I.astype('f')
{codec_lines}
{w_line}
x,y=mgrid[-49.5:50,-49.5:50];D=c_[y.ravel(),-x.ravel()].astype('f')
b=array([[-.68,-1.2,-.62],[.68,1.2,1.06]],'f')
{r_body}"""
        tot = len(code.encode("ascii"))
        if best_code is None or tot < len(best_code.encode("ascii")):
            best_code = code
            best_meta = {
                **meta,
                "total_B": tot,
                "payload_B": len(full_raw),
                "code_B": tot - len(full_raw),
                "h_enc_B": len(h_enc),
                "H_bits": h_bits,
                "zero_pct": zero_pct,
                "n_h": n_h,
                "desc": desc,
            }

    assert best_code is not None and best_meta is not None
    assert "abs(" not in best_code, "Literal abs( found!"
    return best_code, best_meta


def export_r8(
    ckpt_path: Path,
    out_path: Path,
    which: str = "best_q",
    codec: str = "auto",
    drop_mask: bool = True,
    allow_base96: bool = True,
    N_render: int = 64,
    skip_parity: bool = False,
) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if which == "final_ema" and "final_ema_state" in ck:
        st = ck["final_ema_state"]
    elif which == "final_state" and "final_state" in ck:
        st = ck["final_state"]
    else:
        st = ck["state"]
        which = "best_q"
    a = ck["args"]
    code, meta = build_code_r8(
        st, a, io_mode=int(a.get("k_io", 9025)), N_render=N_render,
        codec=codec, drop_mask=drop_mask, allow_base96=allow_base96,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(code.encode("ascii"))
    raw_a, _ = E.audit_source(out_path)
    assert len(raw_a) == meta["total_B"]
    print(
        f"EXPORTED {out_path} [{which}]: {meta['total_B']:,} B ({meta['code_B']:,} code + {meta['payload_B']:,} pay) "
        f"| H={meta['H_bits']:.3f} b/w zeros={meta['zero_pct']:.1f}% h_enc={meta['h_enc_B']:,} B | {meta['desc']}",
        flush=True,
    )
    if not skip_parity:
        diff, max_px, ms = verify_parity_r8(out_path, ck, st, N_render=N_render)
        meta["parity_db"] = diff
        meta["max_px"] = max_px
        meta["ms"] = ms
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", choices=["best_q", "final_state", "final_ema"], default="best_q")
    ap.add_argument("--codec", choices=["auto", "rans", "fixed"], default="auto")
    ap.add_argument("--no_drop_mask", action="store_true")
    ap.add_argument("--no_base96", action="store_true")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--skip_parity", action="store_true")
    args = ap.parse_args()
    export_r8(
        Path(args.ckpt), Path(args.out), which=args.which, codec=args.codec,
        drop_mask=(not args.no_drop_mask), allow_base96=(not args.no_base96),
        N_render=args.N, skip_parity=args.skip_parity,
    )


if __name__ == "__main__":
    main()
