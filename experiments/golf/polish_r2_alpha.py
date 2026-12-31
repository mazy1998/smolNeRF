"""Fast direct discrete ASCII-byte coordinate descent polisher for direct-alpha TiedSIREN (no skip, single sigmoid)."""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(6)

def load_train_subset(view_idxs, stride=4, n_s=28, t0=5.4, t1=2.8):
    d = np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
    imgs = d["images"][view_idxs, ::stride, ::stride].astype(np.float32)
    poses = d["poses"][view_idxs].astype(np.float32)
    f = float(d["focal"])
    ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(ig - 50) / f, -(jg - 50) / f, -np.ones_like(ig)], -1)[::stride, ::stride].astype(np.float32)
    tv = np.linspace(t0, t1, n_s).astype(np.float32)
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
    return (torch.tensor(np.stack(Xs, 0)),
            torch.tensor(np.stack(cs, 0)),
            torch.tensor(np.stack(gts, 0)))

def fwd_alpha(a_t, S_t, Xs, cs, H, L):
    # w = a[:-4].reshape(-1, H) -> (H+9, H): w[:3]=W0, w[3]=b0, w[4:4+H]=Wh, w[4+H]=bh, w[5+H:]=Wo.T
    w = a_t[:-4].reshape(-1, H)
    b_out = a_t[-4:]
    h = torch.sin(Xs @ w[:3] + w[3])
    for _ in range(L - 1):
        h = torch.sin(h @ w[4:4+H] + w[4+H])
    # Exact back-to-front loop matching z=1/(1+exp(h@w[5+H:].T+b_out)); o+=(z[:,1:]-o)*z[:,:1]
    z = torch.sigmoid(-(h @ w[5+H:].T + b_out))  # (V, R, N, 4)
    al = z[..., :1]
    col = z[..., 1:]
    # Vectorized exact back-to-front: o_i = o_{i-1}*(1-al_i) + al_i*col_i
    # Equivalent to front-to-back T_end = cumprod(1-al), since Xs is ordered t=5.4 -> 2.8!
    # So reverse al, col to go near -> far:
    al_r = torch.flip(al, dims=[-2])
    col_r = torch.flip(col, dims=[-2])
    one_m = (1.0 - al_r).squeeze(-1)
    T_end = torch.cumprod(one_m, dim=-1)
    T_prev = torch.cat([torch.ones_like(T_end[..., :1]), T_end[..., :-1]], dim=-1)
    wts = T_prev - T_end
    rgb = (wts.unsqueeze(-1) * col_r).sum(dim=-2)
    return rgb * F.relu(1.0 + (cs @ S_t))[:, None, None]

@torch.no_grad()
def eval_mse(a_t, S_t, Xs, cs, gts, H, L):
    rgb = fwd_alpha(a_t, S_t, Xs, cs, H, L)
    return float(F.mse_loss(rgb.clamp(0.0, 1.0), gts).item())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--n-s", type=int, default=28)
    ap.add_argument("--off", type=float, default=80.5)
    ap.add_argument("--scale", type=float, default=0.0411)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--n-views", type=int, default=30)
    args = ap.parse_args()

    txt = open(args.src, "r", encoding="ascii").read()
    p0 = txt.index('rb"') + 3
    p1 = txt.index('"', p0)
    b_arr = np.frombuffer(txt[p0:p1].encode("ascii"), dtype=np.uint8).astype(np.int64).copy()
    S_t = torch.tensor([4.0 / 67.0, -3.0 / 67.0, 8.0 / 67.0], dtype=torch.float32)
    assert len(b_arr) == (args.H + 9) * args.H + 4, f"len {len(b_arr)}"

    v_idxs = np.linspace(0, 99, args.n_views, dtype=int).tolist()
    Xs, cs, gts = load_train_subset(v_idxs, stride=args.stride, n_s=args.n_s)
    v_chk = list(range(1, 100, 8))
    Xc, cc, gtc = load_train_subset(v_chk, stride=2, n_s=args.n_s)

    def b2a(ba):
        return torch.tensor(((ba.astype(np.float32) - args.off) * args.scale))

    m0 = eval_mse(b2a(b_arr), S_t, Xs, cs, gts, args.H, args.L)
    mc0 = eval_mse(b2a(b_arr), S_t, Xc, cc, gtc, args.H, args.L)
    print(f"Start: {args.src} ({len(txt)} B, {len(b_arr)} bytes) | cd={-10*math.log10(m0):.3f} dB | chk={-10*math.log10(mc0):.3f} dB")

    t0 = time.perf_counter()
    tot_moves = 0
    for p_i in range(args.passes):
        ag = b2a(b_arr).clone().requires_grad_(True)
        rgb = fwd_alpha(ag, S_t, Xs, cs, args.H, args.L)
        loss = F.mse_loss(rgb.clamp(0.0, 1.0), gts)
        loss.backward()
        gf = ag.grad.detach().numpy()
        order = np.argsort(-np.abs(gf))

        p_moves = 0
        best_mse = eval_mse(b2a(b_arr), S_t, Xs, cs, gts, args.H, args.L)
        for j in order:
            v0 = int(b_arr[j])
            best_v = v0
            sgn = -1 if gf[j] > 0 else 1
            for dv in (sgn, -sgn):
                nv = v0 + dv
                if nv < 35 or nv > 126 or (j == len(b_arr) - 1 and nv == 92):
                    continue
                b_arr[j] = nv
                mn = eval_mse(b2a(b_arr), S_t, Xs, cs, gts, args.H, args.L)
                if mn < best_mse - 1e-8:
                    best_mse = mn; best_v = nv; break
            b_arr[j] = best_v
            if best_v != v0:
                p_moves += 1; tot_moves += 1
        mc = eval_mse(b2a(b_arr), S_t, Xc, cc, gtc, args.H, args.L)
        print(f"  Pass {p_i+1}: cd={-10*math.log10(best_mse):.3f} dB | chk={-10*math.log10(mc):.3f} dB (+{-10*math.log10(mc)+10*math.log10(mc0):.3f} dB) | moves={p_moves} | {time.perf_counter()-t0:.1f}s")
        if p_moves == 0:
            break

    new_raw = bytes(int(v) for v in b_arr).decode("ascii")
    out_txt = txt[:p0] + new_raw + txt[p1:]
    assert len(out_txt) == len(txt)
    open(args.out, "w", encoding="ascii").write(out_txt)
    print(f"Wrote {args.out}: {len(out_txt)} bytes (moves={tot_moves})")

if __name__ == "__main__":
    main()
