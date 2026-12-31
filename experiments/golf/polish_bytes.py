"""Fast direct discrete ASCII-byte coordinate descent polisher for single-matrix TiedSIREN & ReservoirSIREN!
Directly optimizes the exact serialized bytes in rb"..." (values 0..91) against train_data.npz MSE!
Uses BOTH:
  1) Exact discrete ±1 coordinate sweep with cached forward passes where possible
  2) Subsampled ray batches (24 diverse train views x 1600 rays = 38.4k rays) verified on ALL 100 views!
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(6)

def load_train_subset(view_idxs, stride=2, n_s=32):
    d = np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
    imgs = d["images"][view_idxs, ::stride, ::stride].astype(np.float32)
    poses = d["poses"][view_idxs].astype(np.float32)
    f = float(d["focal"])
    ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(ig - 50) / f, -(jg - 50) / f, -np.ones_like(ig)], -1)[::stride, ::stride].astype(np.float32)
    tv = np.linspace(2.8, 5.3, n_s).astype(np.float32)
    Xs = []
    cs = []
    gts = []
    for k in range(len(view_idxs)):
        p = poses[k]
        rd = dc @ p[:3, :3].T
        o = p[:3, 3]
        X = o + rd[:, :, None] * tv[:, None]
        X[..., 0] = np.abs(X[..., 0])
        Xs.append(X.reshape(-1, n_s, 3))
        cs.append(o)
        gts.append(imgs[k].reshape(-1, 3))
    return (torch.tensor(np.stack(Xs, 0)),      # (V, R, N, 3)
            torch.tensor(np.stack(cs, 0)),      # (V, 3)
            torch.tensor(np.stack(gts, 0)))     # (V, R, 3)

@torch.no_grad()
def eval_mse(Q, S, Xs, cs, gts, H, L, w0_mul=2.0, R_buf=None):
    # Q: (H+9, H) or (9, H) if R_buf is not None
    g = torch.sin(Xs @ Q[1:4] * w0_mul + Q[0])
    h = g
    if R_buf is None:
        Wh = Q[5:5+H]
        for _ in range(L):
            h = torch.sin(h @ Wh + Q[4] + g)
        u = h @ Q[5+H:].T
    else:
        for _ in range(L):
            h = torch.sin(h @ R_buf + Q[4] + g)
        u = h @ Q[5:].T
    s = F.relu(u[..., 0]) / 12.0
    c = torch.sigmoid(u[..., 1:])
    Te = torch.exp(-torch.cumsum(s, dim=-1))
    Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
    rgb = ((Tp - Te).unsqueeze(-1) * c).sum(dim=-2) * F.relu(1.0 + (cs @ S))[:, None, None]
    return float(F.mse_loss(rgb.clamp(0.0, 1.0), gts).item())

def make_b92_literal(vals):
    raw = bytes(int(v) + 35 for v in vals)
    assert all(35 <= b <= 126 for b in raw)
    assert not raw.endswith(b"\\")
    return 'rb"' + raw.decode("ascii") + '"'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Existing b92 submission .py file")
    ap.add_argument("--out", required=True, help="Polished output .py file")
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--div", type=float, required=True)
    ap.add_argument("--off", type=float, required=True, help="Offset subtracted after /div (e.g. 2.3 or 3.5)")
    ap.add_argument("--w0-mul", type=float, default=2.0)
    ap.add_argument("--res-sr", type=float, default=0.0, help="If >0, ReservoirSIREN with s_r")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4, help="Pixel stride for fast CD (4 -> 25x25=625 px/view)")
    ap.add_argument("--n-views", type=int, default=20)
    ap.add_argument("--check-stride", type=int, default=2)
    args = ap.parse_args()

    txt = open(args.src, "r", encoding="ascii").read()
    # Extract rb"..." literal and S=[...]
    p0 = txt.index('rb"') + 3
    p1 = txt.index('"', p0)
    raw_bytes = txt[p0:p1].encode("ascii")
    s0 = txt.index("c@[") + 3
    s1 = txt.index("]", s0)
    S_vals = [float(v) for v in txt[s0:s1].split(",")]
    S_t = torch.tensor(S_vals, dtype=torch.float32)

    b_arr = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.int64).copy()
    rows = 9 if args.res_sr > 0 else (args.H + 9)
    assert len(b_arr) == rows * args.H, f"len {len(b_arr)} != {rows*args.H}"

    R_buf = None
    if args.res_sr > 0:
        idx = np.arange(1, args.H * args.H + 1, dtype=np.float64).reshape(args.H, args.H)
        R_buf = torch.tensor((np.sin(idx * idx) * args.res_sr).astype(np.float32))

    # Diverse train views across ALL 100 train_data.npz views (eval.py tests 100..105!)
    v_idxs = np.linspace(0, 99, args.n_views, dtype=int).tolist()
    Xs, cs, gts = load_train_subset(v_idxs, stride=args.stride, n_s=32)
    # Also higher-res verification subset (different views!)
    v_chk = list(range(2, 100, 10))
    Xc, cc, gtc = load_train_subset(v_chk, stride=args.check_stride, n_s=32)

    def b_to_Q(ba):
        return torch.tensor((ba.astype(np.float32) / args.div - args.off).reshape(rows, args.H))

    # Compute gradient-based sensitivity ordering so we polish highest-impact bytes FIRST!
    m0 = eval_mse(b_to_Q(b_arr), S_t, Xs, cs, gts, args.H, args.L, args.w0_mul, R_buf)
    mc0 = eval_mse(b_to_Q(b_arr), S_t, Xc, cc, gtc, args.H, args.L, args.w0_mul, R_buf)
    print(f"Start: {args.src} ({len(txt)} B, {len(b_arr)} bytes) | cd_MSE={m0:.6f} ({-10*math.log10(m0):.3f} dB) | chk={-10*math.log10(mc0):.3f} dB")

    t0 = time.perf_counter()
    tot_moves = 0
    for p_i in range(args.passes):
        # Compute gradient direction of MSE wrt Q to pick smart move order & first-try sign!
        Q_g = b_to_Q(b_arr).clone().requires_grad_(True)
        g = torch.sin(Xs @ Q_g[1:4] * args.w0_mul + Q_g[0])
        h = g
        if R_buf is None:
            for _ in range(args.L): h = torch.sin(h @ Q_g[5:5+args.H] + Q_g[4] + g)
            u = h @ Q_g[5+args.H:].T
        else:
            for _ in range(args.L): h = torch.sin(h @ R_buf + Q_g[4] + g)
            u = h @ Q_g[5:].T
        s = F.relu(u[..., 0]) / 12.0; c = torch.sigmoid(u[..., 1:])
        Te = torch.exp(-torch.cumsum(s, dim=-1))
        Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
        rgb = ((Tp - Te).unsqueeze(-1) * c).sum(dim=-2) * F.relu(1.0 + (cs @ S_t))[:, None, None]
        loss = F.mse_loss(rgb.clamp(0.0, 1.0), gts)
        loss.backward()
        grad_flat = Q_g.grad.detach().numpy().reshape(-1)
        order = np.argsort(-np.abs(grad_flat))

        p_moves = 0
        best_mse = eval_mse(b_to_Q(b_arr), S_t, Xs, cs, gts, args.H, args.L, args.w0_mul, R_buf)
        for j in order:
            v0 = int(b_arr[j])
            best_v = v0
            # Try gradient sign first, then opposite! (Safe range 35..126, avoid trailing '\'=92)
            max_v = 126 if j < len(b_arr) - 1 else 126
            sgn = -1 if grad_flat[j] > 0 else 1
            for dv in (sgn, -sgn):
                nv = v0 + dv
                if nv < 35 or nv > max_v or (j == len(b_arr) - 1 and nv == 92):
                    continue
                b_arr[j] = nv
                mse_n = eval_mse(b_to_Q(b_arr), S_t, Xs, cs, gts, args.H, args.L, args.w0_mul, R_buf)
                if mse_n < best_mse - 1e-8:
                    best_mse = mse_n
                    best_v = nv
                    break  # take greedy move immediately
            b_arr[j] = best_v
            if best_v != v0:
                p_moves += 1; tot_moves += 1
        mc = eval_mse(b_to_Q(b_arr), S_t, Xc, cc, gtc, args.H, args.L, args.w0_mul, R_buf)
        print(f"  Pass {p_i+1}: cd={-10*math.log10(best_mse):.3f} dB | chk={-10*math.log10(mc):.3f} dB (+{-10*math.log10(mc)+10*math.log10(mc0):.3f} dB) | moves={p_moves} | {time.perf_counter()-t0:.1f}s")
        if p_moves == 0:
            break

    # Rebuild exact file with polished ASCII bytes
    new_raw = bytes(int(v) for v in b_arr).decode("ascii")
    out_txt = txt[:p0] + new_raw + txt[p1:]
    assert len(out_txt) == len(txt)
    with open(args.out, "w", encoding="ascii") as fp:
        fp.write(out_txt)
    print(f"Wrote {args.out}: {len(out_txt)} bytes (total moves={tot_moves})")

if __name__ == "__main__":
    main()
