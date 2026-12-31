"""Fast cached direct discrete ASCII-byte coordinate descent polisher for r2_hifi TiedSIRENs.
Supports row layout [sig(1), rgb(3), b0(1), W0(3), bh(1), Wh(H)] and BOTH 'relu' & 'sig' modes.
STRICTLY reads data/train_data.npz ONLY (never tiny_nerf_data.npz).
Caches `g` when polishing [bh, Wh] and caches `h` when polishing [sig, rgb] for huge speedups!
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

DATA_PATH = "/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz"


def load_train_subset(view_idxs, stride=4, n_s=32, t_near=2.8, t_far=5.3):
    d = np.load(DATA_PATH)
    imgs = d["images"][view_idxs, ::stride, ::stride].astype(np.float32)
    poses = d["poses"][view_idxs].astype(np.float32)
    f = float(d["focal"])
    ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(ig - 50) / f, -(jg - 50) / f, -np.ones_like(ig)], -1)[::stride, ::stride].astype(np.float32)
    tv = np.linspace(t_near, t_far, n_s).astype(np.float32)
    Xs, cs, gts = [], [], []
    for k in range(len(view_idxs)):
        p = poses[k]
        rd = dc @ p[:3, :3].T
        o = p[:3, 3]
        X = o + rd[:, :, None] * tv[:, None]
        X[..., 0] = np.abs(X[..., 0])
        Xs.append(X.reshape(-1, n_s, 3))
        cs.append(o)
        gts.append(imgs[k].reshape(-1, 3))
    return (
        torch.tensor(np.stack(Xs, 0)),   # (V, R, N, 3)
        torch.tensor(np.stack(cs, 0)),   # (V, 3)
        torch.tensor(np.stack(gts, 0)),  # (V, R, 3)
    )


@torch.no_grad()
def composite_from_u(u, gain, gts, mode="relu", s_div=12.0, sig_mul=1.0, sig_add=0.0):
    u0 = u[..., 0]
    ur = u[..., 1:]
    c = torch.sigmoid(-ur)
    if mode == "relu":
        s = F.relu(u0) / s_div
        Te = torch.exp(-torch.cumsum(s, dim=-1))
        Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
        w = Tp - Te
    else:
        z = u0 * sig_mul + sig_add
        a = torch.sigmoid(-z)
        Te = torch.exp(torch.cumsum(-F.softplus(-z), dim=-1))
        Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
        w = Tp * a
    rgb = (w.unsqueeze(-1) * c).sum(dim=-2) * gain
    return float(F.mse_loss(rgb.clamp(0.0, 1.0), gts).item())


@torch.no_grad()
def forward_h_from_g(g, Q, L):
    h = g
    bh = Q[8]
    Wh = Q[9:]
    for _ in range(L):
        h = torch.sin(h @ Wh + bh + g)
    return h


@torch.no_grad()
def forward_g(Xs, Q, w0_mul=2.0):
    return torch.sin(Xs @ Q[5:8] * w0_mul + Q[4])


@torch.no_grad()
def eval_mse_full(Q, gain, Xs, gts, L, mode="relu", w0_mul=2.0, s_div=12.0, sig_mul=1.0, sig_add=0.0):
    g = forward_g(Xs, Q, w0_mul)
    h = forward_h_from_g(g, Q, L)
    u = h @ Q[:4].T
    return composite_from_u(u, gain, gts, mode, s_div, sig_mul, sig_add)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Checkpoint from train_r2.py")
    ap.add_argument("--out", required=True, help="Output submission .py file")
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--n-views", type=int, default=25)
    ap.add_argument("--check-stride", type=int, default=2)
    ap.add_argument("--step-rad", type=int, default=1, help="Check ±1..±step_rad (1 is fast & usually sufficient)")
    ap.add_argument("--tune-S", action="store_true", help="Also polish S gain vector")
    ap.add_argument("--S-expr", default="")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ta = ck["args"]
    H = ta["H"]
    L = ta["L"]
    div = float(ta["div"])
    off = float(ta["off"])
    mode = ta["mode"]
    w0_mul = float(ta["w0_mul"])
    s_div = float(ta["s_div"])
    sig_mul = float(ta["sig_mul"])
    sig_add = float(ta["sig_add"])
    t_near = float(ta["t_near"])
    t_far = float(ta["t_far"])
    n_s = int(ta["n_s"])

    b_arr = ck["b"].reshape(-1).astype(np.int64).copy()
    rows = H + 9
    assert len(b_arr) == rows * H

    S_expr = args.S_expr if args.S_expr else ck.get("S_expr", "[.06,-.04,.12]")
    # Parse S vector safely from S_expr
    import re
    if "/" in S_expr:
        arr_part, den_part = S_expr.split("/")
        S_vals = [float(x) / float(den_part) for x in arr_part.strip("[]").split(",")]
    else:
        S_vals = [float(x) for x in S_expr.strip("[]").split(",")]
    S_t = torch.tensor(S_vals, dtype=torch.float32)

    v_idxs = np.linspace(0, 99, args.n_views, dtype=int).tolist()
    Xs, cs, gts = load_train_subset(v_idxs, stride=args.stride, n_s=n_s, t_near=t_near, t_far=t_far)
    v_chk = list(range(3, 100, 10))
    Xc, cc, gtc = load_train_subset(v_chk, stride=args.check_stride, n_s=n_s, t_near=t_near, t_far=t_far)

    gain_tr = F.relu(1.0 + (cs @ S_t))[:, None, None]
    gain_ch = F.relu(1.0 + (cc @ S_t))[:, None, None]

    def b_to_Q(ba):
        return torch.tensor((ba.astype(np.float32) / div - off).reshape(rows, H))

    m0 = eval_mse_full(b_to_Q(b_arr), gain_tr, Xs, gts, L, mode, w0_mul, s_div, sig_mul, sig_add)
    mc0 = eval_mse_full(b_to_Q(b_arr), gain_ch, Xc, gtc, L, mode, w0_mul, s_div, sig_mul, sig_add)
    print(f"Start polish {args.ckpt} | H={H} L={L} mode={mode} div={div} off={off} | cd={-10*math.log10(m0):.3f} dB | chk={-10*math.log10(mc0):.3f} dB", flush=True)

    t0 = time.perf_counter()
    tot_moves = 0
    for p_i in range(args.passes):
        # Compute gradient wrt Q for smart ordering and first-try direction
        Q_g = b_to_Q(b_arr).clone().requires_grad_(True)
        g = torch.sin(Xs @ Q_g[5:8] * w0_mul + Q_g[4])
        h = g
        for _ in range(L):
            h = torch.sin(h @ Q_g[9:] + Q_g[8] + g)
        u = h @ Q_g[:4].T
        u0, ur = u[..., 0], u[..., 1:]
        c = torch.sigmoid(-ur)
        if mode == "relu":
            s = F.relu(u0) / s_div
            Te = torch.exp(-torch.cumsum(s, dim=-1))
            Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
            w = Tp - Te
        else:
            z = u0 * sig_mul + sig_add
            a = torch.sigmoid(-z)
            Te = torch.exp(torch.cumsum(-F.softplus(-z), dim=-1))
            Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
            w = Tp * a
        rgb = (w.unsqueeze(-1) * c).sum(dim=-2) * gain_tr
        loss = F.mse_loss(rgb.clamp(0.0, 1.0), gts)
        loss.backward()
        grad_flat = Q_g.grad.detach().numpy().reshape(-1)

        p_moves = 0
        Q_cur = b_to_Q(b_arr)
        best_mse = eval_mse_full(Q_cur, gain_tr, Xs, gts, L, mode, w0_mul, s_div, sig_mul, sig_add)

        # Group 1: Wo (rows 0..3) — cache h! (SUPER FAST)
        g_cur = forward_g(Xs, Q_cur, w0_mul)
        h_cur = forward_h_from_g(g_cur, Q_cur, L)
        u_cur = h_cur @ Q_cur[:4].T
        idx_wo = np.arange(0, 4 * H)
        idx_wo = idx_wo[np.argsort(-np.abs(grad_flat[idx_wo]))]
        for j in idx_wo:
            row_i, col_i = j // H, j % H
            v0 = int(b_arr[j])
            best_v = v0
            sgn = -1 if grad_flat[j] > 0 else 1
            deltas = []
            for rad in range(1, args.step_rad + 1):
                deltas.extend([sgn * rad, -sgn * rad])
            for dv in deltas:
                nv = v0 + dv
                if nv < 35 or nv > 126:
                    continue
                dq = (nv - v0) / div
                u_try = u_cur.clone()
                u_try[..., row_i] = u_cur[..., row_i] + h_cur[..., col_i] * dq
                mse_n = composite_from_u(u_try, gain_tr, gts, mode, s_div, sig_mul, sig_add)
                if mse_n < best_mse - 1e-8:
                    best_mse = mse_n
                    best_v = nv
                    if abs(dv) == 1:
                        break
            if best_v != v0:
                dq = (best_v - v0) / div
                u_cur[..., row_i] += h_cur[..., col_i] * dq
                b_arr[j] = best_v
                Q_cur[row_i, col_i] = best_v / div - off
                p_moves += 1; tot_moves += 1

        # Group 2: Wh, bh (rows 8..H+8) — cache g!
        idx_wh = np.arange(8 * H, rows * H)
        idx_wh = idx_wh[np.argsort(-np.abs(grad_flat[idx_wh]))]
        for j in idx_wh:
            row_i, col_i = j // H, j % H
            v0 = int(b_arr[j])
            best_v = v0
            sgn = -1 if grad_flat[j] > 0 else 1
            for dv in (sgn, -sgn):
                nv = v0 + dv
                if nv < 35 or nv > 126 or (j == len(b_arr) - 1 and nv == 92):
                    continue
                old_q = Q_cur[row_i, col_i].item()
                Q_cur[row_i, col_i] = nv / div - off
                h_try = forward_h_from_g(g_cur, Q_cur, L)
                u_try = h_try @ Q_cur[:4].T
                mse_n = composite_from_u(u_try, gain_tr, gts, mode, s_div, sig_mul, sig_add)
                if mse_n < best_mse - 1e-8:
                    best_mse = mse_n
                    best_v = nv
                    break
                Q_cur[row_i, col_i] = old_q
            if best_v != v0:
                b_arr[j] = best_v
                Q_cur[row_i, col_i] = best_v / div - off
                p_moves += 1; tot_moves += 1

        # Group 3: b0, W0 (rows 4..7) — full forward
        idx_w0 = np.arange(4 * H, 8 * H)
        idx_w0 = idx_w0[np.argsort(-np.abs(grad_flat[idx_w0]))]
        for j in idx_w0:
            row_i, col_i = j // H, j % H
            v0 = int(b_arr[j])
            best_v = v0
            sgn = -1 if grad_flat[j] > 0 else 1
            for dv in (sgn, -sgn):
                nv = v0 + dv
                if nv < 35 or nv > 126:
                    continue
                old_q = Q_cur[row_i, col_i].item()
                Q_cur[row_i, col_i] = nv / div - off
                mse_n = eval_mse_full(Q_cur, gain_tr, Xs, gts, L, mode, w0_mul, s_div, sig_mul, sig_add)
                if mse_n < best_mse - 1e-8:
                    best_mse = mse_n
                    best_v = nv
                    break
                Q_cur[row_i, col_i] = old_q
            if best_v != v0:
                b_arr[j] = best_v
                Q_cur[row_i, col_i] = best_v / div - off
                p_moves += 1; tot_moves += 1

        mc = eval_mse_full(Q_cur, gain_ch, Xc, gtc, L, mode, w0_mul, s_div, sig_mul, sig_add)
        print(f"  Pass {p_i+1}: cd={-10*math.log10(best_mse):.3f} dB | chk={-10*math.log10(mc):.3f} dB (+{-10*math.log10(mc)+10*math.log10(mc0):.3f}) | moves={p_moves} | {time.perf_counter()-t0:.1f}s", flush=True)
        if p_moves == 0:
            break

    # Optional: search ultra-compact rational S = [a, b, d] / K on chk subset
    if args.tune_S:
        with torch.no_grad():
            Q_f = b_to_Q(b_arr)
            g_c = forward_g(Xc, Q_f, w0_mul)
            h_c = forward_h_from_g(g_c, Q_f, L)
            u_c = h_c @ Q_f[:4].T
            u0, ur = u_c[..., 0], u_c[..., 1:]
            c = torch.sigmoid(-ur)
            if mode == "relu":
                s = F.relu(u0) / s_div
                Te = torch.exp(-torch.cumsum(s, dim=-1))
                Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
                w = Tp - Te
            else:
                z = u0 * sig_mul + sig_add
                a = torch.sigmoid(-z)
                Te = torch.exp(torch.cumsum(-F.softplus(-z), dim=-1))
                Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
                w = Tp * a
            rgb_base = (w.unsqueeze(-1) * c).sum(dim=-2)  # (V, R, 3)
            # Fit optimal float S by least squares: rgb_base * (1 + cc@S) ~ gtc
            num = ((rgb_base * (gtc - rgb_base)).sum(dim=(1, 2))).numpy()
            den = ((rgb_base ** 2).sum(dim=(1, 2))).numpy()
            # Weighted LS on cc: sum den_v * (cc_v @ S - num_v/den_v)^2
            A = cc.numpy() * np.sqrt(den)[:, None]
            y_ls = num / np.maximum(den, 1e-8) * np.sqrt(den)
            S_opt, *_ = np.linalg.lstsq(A, y_ls, rcond=None)
            print(f"  Optimal float S: {S_opt.round(4)}", flush=True)
            # Pick best short expression (same or shorter bytes!)
            cands = [(S_expr, np.array(S_vals))]
            for K in (9, 10, 12, 16, 20, 25, 30, 40, 50, 60, 80, 99):
                iv = np.rint(S_opt * K).astype(int)
                if np.all(np.abs(iv) <= 9):
                    expr = f"[{iv[0]},{iv[1]},{iv[2]}]/{K}"
                    cands.append((expr, iv / float(K)))
            best_s_mse = 1e9
            best_expr = S_expr
            for expr, sv in cands:
                gn = F.relu(1.0 + (cc @ torch.tensor(sv, dtype=torch.float32)))[:, None, None]
                mse_s = float(F.mse_loss((rgb_base * gn).clamp(0, 1), gtc).item())
                if mse_s < best_s_mse:
                    best_s_mse = mse_s
                    best_expr = expr
            # Prefer shorter expr if within 0.01 dB
            print(f"  Best S expr: {best_expr} ({-10*math.log10(best_s_mse):.3f} dB, len={len(best_expr)})", flush=True)
            S_expr = best_expr

    # Build submission file
    import sys
    sys.path.insert(0, "/Users/mazeyarmoeini/Desktop/dev/smolNeRF/experiments/r2_hifi")
    from train_r2 import build_submission_code
    code = build_submission_code(
        b_arr, H, L, div, off, mode=mode, w0_mul=w0_mul, s_div=s_div,
        sig_mul=sig_mul, sig_add=sig_add, t_near=t_near, t_far=t_far, n_s=n_s,
        S_expr=S_expr, use_skip=not ta.get("no_skip", False)
    )
    with open(args.out, "w", encoding="ascii") as fp:
        fp.write(code)
    if args.save_ckpt:
        ck["b"] = b_arr.reshape(rows, H)
        ck["S_expr"] = S_expr
        torch.save(ck, args.save_ckpt)
    print(f"Wrote {args.out}: {len(code)} bytes (w={len(b_arr)}, code={len(code)-len(b_arr)}) | total moves={tot_moves}", flush=True)


if __name__ == "__main__":
    main()
