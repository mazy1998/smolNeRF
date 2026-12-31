#!/usr/bin/env python3
"""Direct discrete ASCII-byte coordinate descent polisher for zero-symmetry sub-1 KB TiedSIRENs.
STRICTLY reads data/train_data.npz ONLY. ZERO abs(x) symmetry!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT / "data" / "train_data.npz"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_sub1k_nosym import build_submission_nosym


def load_train_subset(view_idxs, stride=4, n_s=32, t_near=2.8, t_far=5.3, center=49.5):
    d = np.load(DATA_PATH)
    imgs = d["images"][view_idxs, ::stride, ::stride].astype(np.float32)
    poses = d["poses"][view_idxs].astype(np.float32)
    f = float(d["focal"])
    ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(ig - center) / f, -(jg - center) / f, -np.ones_like(ig)], -1)[::stride, ::stride].astype(np.float32)
    tv = np.linspace(t_near, t_far, n_s).astype(np.float32)
    Xs, cs, gts = [], [], []
    for k in range(len(view_idxs)):
        p = poses[k]
        rd = dc @ p[:3, :3].T
        o = p[:3, 3]
        X = o + rd[:, :, None] * tv[:, None]  # ZERO abs(x)!
        Xs.append(X.reshape(-1, n_s, 3))
        cs.append(o)
        gts.append(imgs[k].reshape(-1, 3))
    return torch.tensor(np.stack(Xs, 0)), torch.tensor(np.stack(cs, 0)), torch.tensor(np.stack(gts, 0))


@torch.no_grad()
def composite_from_u(u, gain, gts, mode="sig", s_div=4.0):
    u0, ur = u[..., 0], u[..., 1:]
    c = torch.sigmoid(-ur)
    if mode == "relu":
        s = F.relu(u0) / s_div
        Te = torch.exp(-torch.cumsum(s, dim=-1))
        Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
        w = Tp - Te
    else:
        a = torch.sigmoid(-u0)
        Te = torch.exp(torch.cumsum(-F.softplus(-u0), dim=-1))
        Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
        w = Tp * a
    rgb = (w.unsqueeze(-1) * c).sum(dim=-2) * gain
    return float(F.mse_loss(rgb.clamp(0.0, 1.0), gts).item())


@torch.no_grad()
def forward_h_from_g(g, Q, L, alt_wt=False, use_skip=True):
    h = g
    bh, Wh = Q[8], Q[9:]
    for k in range(L):
        Wm = Wh.T if (alt_wt and (k & 1)) else Wh
        h = torch.sin(h @ Wm + bh + (g if use_skip else 0.0))
    return h


@torch.no_grad()
def forward_g(Xs, Q, w0_mul):
    return torch.sin(Xs @ Q[5:8] * w0_mul + Q[4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--n-views", type=int, default=30)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ta = ck["args"]
    H, L = ta["H"], ta["L"]
    div, off = float(ta["div"]), float(ta["off"])
    mode, w0_mul, s_div = ta["mode"], float(ta["w0_mul"]), float(ta["s_div"])
    alt_wt = bool(ta.get("alt_wt", False))
    no_gain = bool(ta.get("no_gain", False))
    use_skip = not bool(ta.get("no_skip", False))
    center = float(ta.get("center", 49.5))
    t_near, t_far, n_s = float(ta["t_near"]), float(ta["t_far"]), int(ta["n_s"])

    b_arr = ck["b"].reshape(-1).astype(np.int64).copy()
    rows = H + 9
    S_expr = ck.get("S_expr", "")
    S_t = ck["S"].float() if "S" in ck else torch.zeros(3)

    v_idxs = np.linspace(0, 99, args.n_views, dtype=int).tolist()
    Xs, cs, gts = load_train_subset(v_idxs, stride=args.stride, n_s=n_s, t_near=t_near, t_far=t_far, center=center)
    v_chk = list(range(3, 100, 10))
    Xc, cc, gtc = load_train_subset(v_chk, stride=2, n_s=n_s, t_near=t_near, t_far=t_far, center=center)

    gain_tr = 1.0 if no_gain else F.relu(1.0 + (cs @ S_t))[:, None, None]
    gain_ch = 1.0 if no_gain else F.relu(1.0 + (cc @ S_t))[:, None, None]

    def b_to_Q(ba):
        return torch.tensor((ba.astype(np.float32) / div - off).reshape(rows, H))

    def eval_mse(Q, gain, X, gt):
        g = forward_g(X, Q, w0_mul)
        h = forward_h_from_g(g, Q, L, alt_wt, use_skip)
        return composite_from_u(h @ Q[:4].T, gain, gt, mode, s_div)

    m0 = eval_mse(b_to_Q(b_arr), gain_tr, Xs, gts)
    mc0 = eval_mse(b_to_Q(b_arr), gain_ch, Xc, gtc)
    print(f"Start nosym polish {args.ckpt} | H={H} L={L} alt={alt_wt} | cd={-10*math.log10(m0):.3f} dB | chk={-10*math.log10(mc0):.3f} dB", flush=True)

    t0 = time.perf_counter()
    tot_moves = 0
    for p_i in range(args.passes):
        Q_g = b_to_Q(b_arr).clone().requires_grad_(True)
        g = torch.sin(Xs @ Q_g[5:8] * w0_mul + Q_g[4])
        h = g
        for k in range(L):
            Wm = Q_g[9:].T if (alt_wt and (k & 1)) else Q_g[9:]
            h = torch.sin(h @ Wm + Q_g[8] + (g if use_skip else 0.0))
        u = h @ Q_g[:4].T
        u0, ur = u[..., 0], u[..., 1:]
        c = torch.sigmoid(-ur)
        if mode == "relu":
            s = F.relu(u0) / s_div
            Te = torch.exp(-torch.cumsum(s, dim=-1))
            Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
            w = Tp - Te
        else:
            a = torch.sigmoid(-u0)
            Te = torch.exp(torch.cumsum(-F.softplus(-u0), dim=-1))
            Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
            w = Tp * a
        loss = F.mse_loss(((w.unsqueeze(-1) * c).sum(dim=-2) * gain_tr).clamp(0.0, 1.0), gts)
        loss.backward()
        grad_flat = Q_g.grad.detach().numpy().reshape(-1)

        Q_cur = b_to_Q(b_arr)
        best_mse = eval_mse(Q_cur, gain_tr, Xs, gts)
        p_moves = 0

        # Group 1: Wo (cached h!)
        g_cur = forward_g(Xs, Q_cur, w0_mul)
        h_cur = forward_h_from_g(g_cur, Q_cur, L, alt_wt, use_skip)
        u_cur = h_cur @ Q_cur[:4].T
        for j in np.arange(0, 4 * H)[np.argsort(-np.abs(grad_flat[:4*H]))]:
            ri, ci = j // H, j % H
            v0 = int(b_arr[j]); sgn = -1 if grad_flat[j] > 0 else 1
            for dv in (sgn, -sgn):
                nv = v0 + dv
                if nv < 35 or nv > 126: continue
                u_try = u_cur.clone(); u_try[..., ri] = u_cur[..., ri] + h_cur[..., ci] * ((nv - v0) / div)
                mn = composite_from_u(u_try, gain_tr, gts, mode, s_div)
                if mn < best_mse - 1e-8:
                    best_mse = mn; u_cur = u_try; b_arr[j] = nv; Q_cur[ri, ci] = nv / div - off; p_moves += 1; tot_moves += 1; break

        # Group 2: Wh, bh (cached g!)
        iw = np.arange(8 * H, rows * H)
        for j in iw[np.argsort(-np.abs(grad_flat[iw]))]:
            ri, ci = j // H, j % H
            v0 = int(b_arr[j]); sgn = -1 if grad_flat[j] > 0 else 1
            for dv in (sgn, -sgn):
                nv = v0 + dv
                if nv < 35 or nv > 126 or (j == len(b_arr) - 1 and nv == 92): continue
                old_q = Q_cur[ri, ci].item(); Q_cur[ri, ci] = nv / div - off
                mn = composite_from_u(forward_h_from_g(g_cur, Q_cur, L, alt_wt, use_skip) @ Q_cur[:4].T, gain_tr, gts, mode, s_div)
                if mn < best_mse - 1e-8:
                    best_mse = mn; b_arr[j] = nv; p_moves += 1; tot_moves += 1; break
                Q_cur[ri, ci] = old_q

        # Group 3: b0, W0
        i0 = np.arange(4 * H, 8 * H)
        for j in i0[np.argsort(-np.abs(grad_flat[i0]))]:
            ri, ci = j // H, j % H
            v0 = int(b_arr[j]); sgn = -1 if grad_flat[j] > 0 else 1
            for dv in (sgn, -sgn):
                nv = v0 + dv
                if nv < 35 or nv > 126: continue
                old_q = Q_cur[ri, ci].item(); Q_cur[ri, ci] = nv / div - off
                mn = eval_mse(Q_cur, gain_tr, Xs, gts)
                if mn < best_mse - 1e-8:
                    best_mse = mn; b_arr[j] = nv; p_moves += 1; tot_moves += 1; break
                Q_cur[ri, ci] = old_q

        mc = eval_mse(Q_cur, gain_ch, Xc, gtc)
        print(f"  Pass {p_i+1}: cd={-10*math.log10(best_mse):.3f} dB | chk={-10*math.log10(mc):.3f} dB (+{-10*math.log10(mc)+10*math.log10(mc0):.3f}) | moves={p_moves} | {time.perf_counter()-t0:.1f}s", flush=True)
        if p_moves == 0:
            break

    code = build_submission_nosym(
        b_arr, H, L, div, off, mode=mode, w0_mul=w0_mul, s_div=s_div,
        t_near=t_near, t_far=t_far, n_s=n_s, S_expr=S_expr, alt_wt=alt_wt,
        center=center, use_skip=use_skip,
    )
    Path(args.out).write_text(code, encoding="ascii")
    if args.save_ckpt:
        ck["b"] = b_arr.reshape(rows, H)
        torch.save(ck, args.save_ckpt)
    print(f"Wrote {args.out}: {len(code)} B | moves={tot_moves}", flush=True)


if __name__ == "__main__":
    main()
