#!/usr/bin/env python3
"""Round 7 Exporter supporting:
  - Per-layer odd symmetric quantization levels k_layers (e.g. 67,45,41,43)
    packed into ONE single tie-free portable base-95 rANS bitstream!
  - --split_view (view-independent SDF: h_s=sin(z), h_c=sin(z+V), 0 extra params!)
  - --rans_io (optional tie-free rANS95 compression of the 95-level B stream!)
  - Mandatory view-0 parity check against PyTorch forward pass.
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
sys.path.insert(0, str(ROOT / "experiments" / "r6_finale"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rans95_r6 as RC  # noqa: E402
import export_r6 as E6  # noqa: E402
import train_r7 as T7  # noqa: E402


def encode_multi_rans(
    groups: list[tuple[np.ndarray, int, float]],
) -> tuple[bytes, list[tuple[np.ndarray, np.ndarray, int]]]:
    """Encode sequential groups [(syms, levels, tau), ...] into ONE single base-95 rANS stream."""
    tables = [RC.build_cdf(lv, tau, dist="gauss") for _, lv, tau in groups]
    # Encode in strict reverse order across groups and symbols so forward decode matches directly!
    x = 1  # start with smallest positive state >= 1? Wait: match decoder init `x < M`
    # Use M_last as initial state so final flushed state stays >= M_last
    M_init = tables[-1][2]
    x = M_init
    digits: list[int] = []
    for (syms, _, _), (F, C, M) in zip(reversed(groups), reversed(tables)):
        F_l = [int(v) for v in F]
        C_l = [int(v) for v in C]
        for s in reversed(syms.reshape(-1)):
            si = int(s)
            f_s = F_l[si]
            c_s = C_l[si]
            x_max = 95 * f_s
            while x >= x_max:
                digits.append(x % 95)
                x //= 95
            x = (x // f_s) * M + (x % f_s) + c_s
    while x > 0:
        digits.append(x % 95)
        x //= 95
    digits.reverse()
    return bytes(d + 32 for d in digits), tables


def decode_multi_rans(raw_ascii: bytes, lengths: list[int], tables: list[tuple[np.ndarray, np.ndarray, int]]) -> list[np.ndarray]:
    bs = [b - 32 for b in raw_ascii]
    p = 0
    x = 0
    nb = len(bs)
    outs = []
    for n_syms, (F, C, M) in zip(lengths, tables):
        arr = np.empty(n_syms, dtype=np.int64)
        for i in range(n_syms):
            while x < M and p < nb:
                x = x * 95 + bs[p]
                p += 1
            r = x % M
            j = int(np.searchsorted(C, r, side="right")) - 1
            arr[i] = j
            x = (x // M) * int(F[j]) + r - int(C[j])
        outs.append(arr)
    return outs


def best_tau_for_groups(sym_list: list[np.ndarray], k_list: list[int]) -> tuple[bytes, float, list[tuple[np.ndarray, np.ndarray, int]]]:
    best = None
    for tau in (0.20, 0.24, 0.26, 0.28, 0.29, 0.30, 0.31, 0.32, 0.34, 0.36, 0.40, 0.45):
        groups = [(s, k, tau) for s, k in zip(sym_list, k_list)]
        enc, tables = encode_multi_rans(groups)
        if best is None or len(enc) < len(best[0]):
            best = (enc, tau, tables)
    assert best is not None
    return best


def verify_parity(py_path: Path, ck: dict, st: dict, N_render: int = 64) -> tuple[float, float]:
    d = np.load(ROOT / "data" / "train_data.npz")
    img0 = d["images"][0].astype(np.float32)
    pose0 = d["poses"][0].astype(np.float32)
    focal = float(d["focal"])
    a = ck["args"]
    model = T7.R7NeRF(
        H=int(a["H"]), L=int(a["L"]), k_layers=list(a["k_layers"]),
        k_io=int(a.get("k_io", 9025)), w0=float(a.get("w0", 20.0)),
        view_mode=a.get("view_mode", "full"), split_view=bool(a.get("split_view", False)),
    ).cpu()
    model.load_state_dict(st)
    model.eval()

    i0, j0 = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(i0 - 49.5) / focal, -(j0 - 49.5) / focal, -np.ones_like(i0)], -1).astype(np.float32)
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
        cr, _ = T7.render_rays_r7(
            model, torch.from_numpy(ro[idx]), torch.from_numpy(rd[idx]),
            torch.from_numpy(tn[idx]), torch.from_numpy(tf[idx]), N=N_render, jitter=False, qmode="hard",
        )
        ref[idx] = cr.numpy()
    ref = np.clip(ref, 0, 1).reshape(100, 100, 3)

    spec = importlib.util.spec_from_file_location("sub_mod_r7", str(py_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t0 = time.perf_counter()
    out = np.asarray(mod.r(pose0.copy(), focal), dtype=np.float32)
    ms = (time.perf_counter() - t0) * 1000.0
    assert out.shape == (100, 100, 3) and np.all(np.isfinite(out))
    out = np.clip(out, 0, 1)
    p_ref = -10.0 * math.log10(max(float(np.mean((ref - img0) ** 2)), 1e-10))
    p_out = -10.0 * math.log10(max(float(np.mean((out - img0) ** 2)), 1e-10))
    diff = abs(p_out - p_ref)
    max_px = float(np.max(np.abs(out - ref)))
    print(f"  PARITY view0: torch_q={p_ref:.3f} dB | export={p_out:.3f} dB | |diff|={diff:.4f} dB | max_px={max_px:.4f} | {ms:.0f} ms/fr")
    return diff, ms


def export_r7(ckpt_path: Path, out_path: Path, rans_io: bool = False, use_final_ema: bool = True, N_render: int = 64):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["final_ema_state"] if (use_final_ema and "final_ema_state" in ck) else ck["state"]
    a = ck["args"]
    H = int(a["H"])
    L = int(a["L"])
    k_layers = [int(x) for x in a["k_layers"]]
    split_view = bool(a.get("split_view", False))
    assert L == 4 and a.get("view_mode", "full") == "full"

    A_np = st["A.w"].cpu().numpy().astype(np.float32) / E6.RAD_NP[:, None]
    b0_np = st["b0.w"].cpu().numpy().astype(np.float32) - E6.CTR_NP @ A_np
    Wo_np = st["Wout.w"].cpu().numpy().astype(np.float32)
    bo_np = st["bout.w"].cpu().numpy().astype(np.float32).copy()
    bs_np = [st[f"bs.{k}.w"].cpu().numpy().astype(np.float32) for k in range(L)]
    V_np = st["V.w"].cpu().numpy().astype(np.float32)
    Ws_np = [st[f"Ws.{k}.w"].cpu().numpy().astype(np.float32) for k in range(L)]
    Ws_sc = [float(st[f"Ws.{k}.scale"].item()) if bool(st[f"Ws.{k}.fixed_scale"].item()) else None for k in range(L)]

    # 1. Mixed 9025 I/O stream (A, b0, Wsig, bo)
    io_arrs = [A_np, b0_np, Wo_np[:, 0], bo_np]
    io_qs, io_scales, io_lens = [], [], []
    for arr in io_arrs:
        q, s = E6.quant_sym(arr, 9025)
        io_qs.append(q.ravel())
        io_scales.append(s)
        io_lens.append(int(arr.size))
    io_bytes = E6.pack_io(np.concatenate(io_qs), 9025)
    n_io_b = len(io_bytes)

    # 2. 95-level B stream (L biases, Wrgb, V)
    b_arrs = list(bs_np) + [Wo_np[:, 1:].T.copy(), V_np]
    b_lens = [H] * L + [3 * H, 3 * H]
    b_qs, b_scales = [], []
    for arr in b_arrs:
        q, s = E6.quant_sym(arr, 95)
        b_qs.append(q.ravel())
        b_scales.append(s)
    b_flat = np.concatenate(b_qs)
    n_b = len(b_flat)

    # 3. Per-layer hidden quantized weights
    h_qs, h_scales = [], []
    for arr, ov, kl in zip(Ws_np, Ws_sc, k_layers):
        q, s = E6.quant_sym(arr, kl, scale=ov)
        h_qs.append(q.ravel())
        h_scales.append(s)

    uniform_k = all(k == k_layers[0] for k in k_layers)
    n_hh = H * H

    # 4. Build unified rANS stream
    if uniform_k and not rans_io:
        h_flat = np.concatenate(h_qs)
        h_enc, tau, dist, F_tab, C_tab, M_val = RC.encode_best_tau(h_flat, k_layers[0])
        assert np.array_equal(h_flat, RC.rans95_decode(h_enc, len(h_flat), F_tab, C_tab, M_val))
        b_bytes = bytes(int(v) + 32 for v in b_flat)
        full_raw = io_bytes + b_bytes + h_enc
        h_off = n_io_b + n_b
        b_dec = f"B=((a[{n_io_b}:{h_off}]/47-1)*repeat([{','.join(E6.fmt_f(s,3) for s in b_scales)}],[{','.join(str(x) for x in b_lens)}])).reshape(-1,{H}).astype('f')"
        codec_lines = (
            f"F=int_(4e3*exp(-.5*(linspace(-1,1,{k_layers[0]})/{E6.fmt_f(tau)})**2))+1;C=r_[0,cumsum(F[:-1])];M=int(F.sum())\n"
            f"s=a[{h_off}:].tolist();S=[];p=x=0;n=len(s)\n"
            f"for k in range({len(h_flat)}):\n"
            f" while x<M and p<n:x=x*95+s[p];p+=1\n"
            f" t_=x%M;j=searchsorted(C,t_,'right')-1;S+=[j];x=x//M*int(F[j])+t_-int(C[j])\n"
            f"S=array(S)"
        )
        w_line = f"W=((S/{(k_layers[0]-1)/2:g}-1)*repeat([{','.join(E6.fmt_f(s,4) for s in h_scales)}],{n_hh})).reshape({L},{H},{H}).astype('f')"
        desc = f"pRANS95(k={k_layers[0]},tau={tau},h={len(h_enc)}B)"
    else:
        sym_groups = ([b_flat] + h_qs) if rans_io else h_qs
        k_groups = ([95] + k_layers) if rans_io else k_layers
        len_groups = [len(s) for s in sym_groups]
        r_enc, tau, tables = best_tau_for_groups(sym_groups, k_groups)
        dec_groups = decode_multi_rans(r_enc, len_groups, tables)
        for g_orig, g_dec in zip(sym_groups, dec_groups):
            assert np.array_equal(g_orig, g_dec), "multi-rANS round-trip mismatch!"
        if rans_io:
            full_raw = io_bytes + r_enc
            r_off = n_io_b
            b_dec_post = f"B=((array(R[0])/47-1)*repeat([{','.join(E6.fmt_f(s,3) for s in b_scales)}],[{','.join(str(x) for x in b_lens)}])).reshape(-1,{H}).astype('f')"
            h_idx_start = 1
        else:
            b_bytes = bytes(int(v) + 32 for v in b_flat)
            full_raw = io_bytes + b_bytes + r_enc
            r_off = n_io_b + n_b
            b_dec_post = f"B=((a[{n_io_b}:{r_off}]/47-1)*repeat([{','.join(E6.fmt_f(s,3) for s in b_scales)}],[{','.join(str(x) for x in b_lens)}])).reshape(-1,{H}).astype('f')"
            h_idx_start = 0

        kt = ",".join(str(k) for k in k_groups)
        lt = ",".join(str(n) for n in len_groups)
        codec_lines = (
            f"s=a[{r_off}:].tolist();p=x=0;n=len(s);R=[]\n"
            f"for K,N in zip(({kt}),({lt})):\n"
            f" F=int_(4e3*exp(-.5*(linspace(-1,1,K)/{E6.fmt_f(tau)})**2))+1;C=r_[0,cumsum(F[:-1])];M=int(F.sum());S=[]\n"
            f" for _ in range(N):\n"
            f"  while x<M and p<n:x=x*95+s[p];p+=1\n"
            f"  t_=x%M;j=searchsorted(C,t_,'right')-1;S+=[j];x=x//M*int(F[j])+t_-int(C[j])\n"
            f" R+=[S]"
        )
        b_dec = b_dec_post
        w_parts = [f"(array(R[{h_idx_start+li}])/{(k_layers[li]-1)/2:g}-1)*{E6.fmt_f(h_scales[li],4)}" for li in range(L)]
        w_line = f"W=array([{','.join(w_parts)}],'f').reshape({L},{H},{H})"
        desc = f"multiRANS95(k={k_layers},rio={int(rans_io)},tau={tau},enc={len(r_enc)}B)"

    lit_expr, _ = RC.sanitize_literal(full_raw)
    io_sc_s = ",".join(E6.fmt_f(s, 4) for s in io_scales)
    io_ln_s = ",".join(str(x) for x in io_lens)
    io_dec = f"I=((a[:{n_io_b}:2]*95+a[1:{n_io_b}:2])/4512-1)*repeat([{io_sc_s}],[{io_ln_s}])"

    b0_s = 3 * H
    b0_e = 4 * H
    ws0 = 4 * H
    ws1 = 5 * H
    bo0 = 5 * H
    bo1 = 5 * H + 4
    beta_val = float(math.exp(min(float(st["log_beta"].item()), math.log(90.0))))
    beta_s = E6.fmt_f(beta_val * 0.5, 4)

    if split_view:
        mlp_lines = (
            f"  z=sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)@W[3]+B[3]+g;h=sin(z)\n"
            f"  v=tanh({beta_s}*(h@I[{ws0}:{ws1}]+I[{bo0}]))+1.00002;E=minimum(1,u/v)[:,None];u=v;o=o*E+(1-E)/(1+exp(-(sin(z+V)@B[{L}:{L+3}].T+I[{bo0+1}:{bo1}])))"
        )
    else:
        mlp_lines = (
            f"  h=sin(sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)@W[3]+B[3]+g+V)\n"
            f"  v=tanh({beta_s}*(h@I[{ws0}:{ws1}]+I[{bo0}]))+1.00002;E=minimum(1,u/v)[:,None];u=v;o=o*E+(1-E)/(1+exp(-(h@B[{L}:{L+3}].T+I[{bo0+1}:{bo1}])))"
        )

    if uniform_k and not rans_io:
        body_head = f"{io_dec};{b_dec};I=I.astype('f')\n{codec_lines}\n{w_line}"
    else:
        body_head = f"{io_dec};I=I.astype('f')\n{codec_lines}\n{b_dec};{w_line}"

    code = f"""from numpy import*
a=r_[*{lit_expr}]-32
{body_head}
x,y=mgrid[-49.5:50,-49.5:50];D=c_[y.ravel(),-x.ravel()].astype('f')
b=array([[-.68,-1.2,-.62],[.68,1.2,1.06]],'f')
def r(p,f):
 *R,c=p.astype('f')[:3].T;d=c_[D/f,D[:,:1]*0-1]@R
 t=(b[:,None]-c)/d;n=t.min(0).max(-1).clip(2.3,5.8);e=t.max(0).min(-1).clip(n,5.8);o=0;u=2.00002;V=(d/linalg.norm(d,2,-1,1))@B[{L+3}:{L+6}]
 for k in r_[{N_render-0.5:g}:0:-1]/{N_render}:
  g=sin((c+d*(n+(e-n)*k)[:,None])@I[:{3*H}].reshape(3,{H})+I[{b0_s}:{b0_e}])
{mlp_lines}
 return o.reshape(100,100,3)"""

    assert "abs(" not in code, "abs( found!"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="ascii")
    tot = len(code.encode("ascii"))
    print(f"EXPORTED {out_path}: {tot:,} B ({tot-len(full_raw):,} code + {len(full_raw):,} payload) | split_view={split_view} | {desc}", flush=True)
    diff, ms = verify_parity(out_path, ck, st, N_render=N_render)
    return tot, diff, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rans_io", action="store_true")
    ap.add_argument("--best_q", action="store_true")
    ap.add_argument("--N", type=int, default=64)
    args = ap.parse_args()
    export_r7(Path(args.ckpt), Path(args.out), rans_io=args.rans_io, use_final_ema=(not args.best_q), N_render=args.N)


if __name__ == "__main__":
    main()
