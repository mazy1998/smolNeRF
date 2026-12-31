#!/usr/bin/env python3
"""Round 9 Track 1 Exporter: Mixed-Radix Big-Int + Exact NeuS + Superposition HashedNet.

Combines A2 (-150 B bit-exact golf) + B1 (`W += alpha * W.swapaxes(1, 2)` or `roll_transpose`).
Tests base-95 vs base-96 automatically, verifies eval.audit_source, zero RuntimeWarnings,
and exact view-0 parity vs PyTorch (<0.01 dB).
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "r6_finale"))
sys.path.insert(0, str(ROOT / "experiments" / "r8_push"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import codec_r8 as C8  # noqa: E402
import eval as E  # noqa: E402
import export_r6 as E6  # noqa: E402
import train_r6 as T6  # noqa: E402
import train_hash_r9 as TH  # noqa: E402


def encode_mixed_radix(syms: list[int], radices: list[int], base: int = 95) -> bytes:
    x = 0
    for s, r in zip(reversed(syms), reversed(radices)):
        assert 0 <= s < r
        x = x * r + int(s)
    digits = []
    if x == 0:
        digits = [0]
    while x > 0:
        digits.append(x % base)
        x //= base
    digits.reverse()
    if base == 95:
        return bytes(d + 32 for d in digits)
    return bytes(10 if d == 95 else d + 32 for d in digits)


def verify_parity(py_path: Path, ck: dict, st: dict, N_render: int = 64) -> tuple[float, float, float]:
    d = np.load(ROOT / "data" / "train_data.npz")
    img0 = d["images"][0].astype(np.float32)
    pose0 = d["poses"][0].astype(np.float32)
    focal = float(d["focal"])
    a = ck["args"]
    model = TH.SuperposHashedNeRF(
        superpos_mode=a.get("superpos_mode", "transpose"), alpha=float(a.get("alpha", 0.5)),
        arch="hashed", H=int(a["H"]), L=int(a["L"]), w0=float(a.get("w0", 20.0)),
        act="siren", render_head="neus", k_hid=int(a.get("k_hid", 49)),
        k_io=int(a.get("k_io", 925)), view_mode="none",
        hash_K=int(a["hash_K"]), hash_mode="standard", cam_gain=True,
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
            torch.from_numpy(tn[idx]), torch.from_numpy(tf[idx]), N=N_render, jitter=False, qmode="hard",
        )
        ref[idx] = cr.numpy()
    ref = np.clip(ref, 0, 1).reshape(100, 100, 3)

    spec = importlib.util.spec_from_file_location("sub_mod_r9h", str(py_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        out = np.asarray(mod.r(pose0.copy(), focal), dtype=np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
    assert not ws, f"RuntimeWarning(s): {[str(w.message) for w in ws]}"
    assert out.shape == (100, 100, 3) and np.all(np.isfinite(out))
    out = np.clip(out, 0, 1)
    p_ref = -10.0 * math.log10(max(float(np.mean((ref - img0) ** 2)), 1e-10))
    p_out = -10.0 * math.log10(max(float(np.mean((out - img0) ** 2)), 1e-10))
    diff = abs(p_out - p_ref)
    max_px = float(np.max(np.abs(out - ref)))
    print(f"  PARITY view0: torch_q={p_ref:.3f} dB | export={p_out:.3f} dB | |diff|={diff:.4f} dB | max_px={max_px:.4f} | {ms:.0f} ms/fr")
    return diff, max_px, ms


def export_hash_r9(ckpt_path: Path, out_path: Path, which: str = "final_ema", N_render: int = 64, skip_parity: bool = False) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck[which] if which in ck else ck["state"]
    a = ck["args"]
    H = int(a["H"])
    L = int(a["L"])
    K = int(a["hash_K"])
    k_hid = int(a.get("k_hid", 49))
    k_io = int(a.get("k_io", 925))
    mode = a.get("superpos_mode", "transpose")
    alpha = float(a.get("alpha", 0.5)) if mode != "none" else 0.0

    A_np = st["A.w"].cpu().numpy().astype(np.float32) / E6.RAD_NP[:, None]
    b0_np = st["b0.w"].cpu().numpy().astype(np.float32) - E6.CTR_NP @ A_np
    Wo_np = st["Wout.w"].cpu().numpy().astype(np.float32)
    bo_np = st["bout.w"].cpu().numpy().astype(np.float32).copy()
    bs_np = [st[f"bs.{k}.w"].cpu().numpy().astype(np.float32) for k in range(L)]
    w_bucket = st["Ws.0.w"].cpu().numpy().astype(np.float32)
    w_sc_ov = float(st["Ws.0.scale"].item()) if bool(st["Ws.0.fixed_scale"].item()) else None

    io_arrs = [A_np, b0_np, Wo_np[:, 0], bo_np]
    io_qs, io_scales, io_lens = [], [], []
    for arr in io_arrs:
        q, s = E6.quant_sym(arr, k_io)
        io_qs.append(q.ravel())
        io_scales.append(s)
        io_lens.append(int(arr.size))
    io_flat = np.concatenate(io_qs)
    n_io = len(io_flat)

    b_arrs = list(bs_np) + [Wo_np[:, 1:].T.copy()]
    b_lens = [H] * L + [3 * H]
    b_qs, b_scales = [], []
    for arr in b_arrs:
        q, s = E6.quant_sym(arr, 95)
        b_qs.append(q.ravel())
        b_scales.append(s)
    b_flat = np.concatenate(b_qs)
    n_b = len(b_flat)

    h_q, h_scale = E6.quant_sym(w_bucket, k_hid, scale=w_sc_ov)
    h_flat = h_q.ravel()

    syms_all = io_flat.astype(int).tolist() + b_flat.astype(int).tolist() + h_flat.astype(int).tolist()
    rad_all = [k_io] * n_io + [95] * n_b + [k_hid] * K

    beta_val = float(math.exp(min(float(st["log_beta"].item()), math.log(90.0))))
    neg_beta_s = E6.fmt_f(-beta_val, 4)
    sv = st["S"].cpu().numpy().astype(np.float32)
    half_io = (k_io - 1) / 2.0
    half_h = (k_hid - 1) / 2.0

    io_sc_s = ",".join(E6.fmt_f(s, 4) for s in io_scales)
    io_ln_s = ",".join(str(x) for x in io_lens)
    b_sc_s = ",".join(E6.fmt_f(s, 3) for s in b_scales)
    b_ln_s = ",".join(str(x) for x in b_lens)
    n_w = L * H * H

    al_s = E6.fmt_f(alpha, 3)
    if mode == "transpose":
        sp_line = f";W+={al_s}*W.swapaxes(1,2)"
    elif mode == "roll_transpose":
        sp_line = f";W+={al_s}*roll(W,1,0).swapaxes(1,2)"
    else:
        sp_line = ""

    assert L == 3
    mlp_line = f"h=sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)"

    best_code = None
    best_pay = 0
    best_base = 95
    for base in (95, 96):
        pay = encode_mixed_radix(syms_all, rad_all, base=base)
        lit = C8.sanitize_literal(pay)
        if base == 95:
            hdr = f"x=0\nfor c in {lit}:x=x*95+c-32"
        else:
            hdr = f"x=0\nfor c in {lit}:x=x*96+(c-32)%117"
        code = f"""from numpy import*
{hdr}
v=[]
for k in[{k_io}]*{n_io}+[95]*{n_b}+[{k_hid}]*{K}:v+=[x%k];x//=k
v=array(v)
I=(v[:{n_io}]/{half_io:g}-1)*repeat([{io_sc_s}],[{io_ln_s}])
B=((v[{n_io}:{n_io+n_b}]/47-1)*repeat([{b_sc_s}],[{b_ln_s}])).reshape(-1,{H})
i=arange({n_w});W=((v[{n_io+n_b}:][(i*7919+104729)%{K}]/{half_h:g}-1)*{E6.fmt_f(h_scale,4)}*((i*2654435761>>16&1)*2-1)).reshape({L},{H},{H}){sp_line}
x,y=mgrid[-49.5:50,-49.5:50];D=c_[y.ravel(),-x.ravel()]
b=array([[-.68,-1.2,-.62],[.68,1.2,1.06]])
def r(p,f):
 *R,c=p[:3].T;d=c_[D/f,D[:,:1]*0-1]@R
 t=(b[:,None]-c)/d;n=t.min(0).max(-1).clip(2.3,5.8);e=t.max(0).min(-1).clip(n,5.8);o=0;u=1
 for k in r_[{N_render-0.5:g}:0:-1]/{N_render}:
  g=sin((c+d*(n+(e-n)*k)[:,None])@I[:{3*H}].reshape(3,{H})+I[{3*H}:{4*H}])
  {mlp_line}
  v=1+exp(({neg_beta_s}*(h@I[{4*H}:{5*H}]+I[{5*H}])).clip(-50,50));E=fmin(1,v/u)[:,None];u=v;o=o*E+(1-E)/(1+exp(-(h@B[{L}:].T+I[{5*H+1}:])))
 return o.reshape(100,100,3)*(1+c@[{E6.fmt_f(sv[0],3)},{E6.fmt_f(sv[1],3)},{E6.fmt_f(sv[2],3)}])"""
        assert "abs(" not in code
        if best_code is None or len(code.encode("ascii")) < len(best_code.encode("ascii")):
            best_code = code
            best_pay = len(pay)
            best_base = base

    assert best_code is not None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(best_code.encode("ascii"))
    raw_a, _ = E.audit_source(out_path)
    tot = len(raw_a)
    print(f"EXPORTED {out_path} [{which}]: {tot:,} B ({tot-best_pay:,} code + {best_pay:,} pay, b{best_base}) | K={K} {mode}(a={alpha})", flush=True)
    meta = {"total_B": tot, "code_B": tot - best_pay, "pay_B": best_pay, "base": best_base}
    if not skip_parity:
        diff, max_px, ms = verify_parity(out_path, ck, st, N_render=N_render)
        meta.update({"parity_db": diff, "max_px": max_px, "ms": ms})
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", choices=["final_ema", "state", "final_state"], default="final_ema")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--skip_parity", action="store_true")
    args = ap.parse_args()
    export_hash_r9(Path(args.ckpt), Path(args.out), which=args.which, N_render=args.N, skip_parity=args.skip_parity)


if __name__ == "__main__":
    main()
