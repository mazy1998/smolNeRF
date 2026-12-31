"""QAT + Multi-Codec Packer + Discrete Coordinate-Descent Polisher for TiedSIREN pure-NeRF."""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_golf_nerf import TiedSIREN, load_data, build_rays, render, eval_views

torch.set_num_threads(6)

def quant_ste(x, scale, K, curve="quad"):
    half = (K - 1) / 2.0
    u = x / (scale + 1e-8)
    if curve == "lin":
        idx_f = torch.round(torch.clamp(u, -1.0, 1.0) * half + half)
        xq = ((idx_f - half) / half) * scale
    elif curve == "quad":
        q_c = torch.sign(u) * torch.sqrt(torch.abs(u) + 1e-12)
        idx_f = torch.round(torch.clamp(q_c, -1.0, 1.0) * half + half)
        q = (idx_f - half) / half
        xq = q * torch.abs(q) * scale
    elif curve == "cubic":
        q_c = torch.sign(u) * torch.pow(torch.abs(u) + 1e-12, 1.0 / 3.0)
        idx_f = torch.round(torch.clamp(q_c, -1.0, 1.0) * half + half)
        q = (idx_f - half) / half
        xq = (q ** 3) * scale
    else:
        raise ValueError(curve)
    return x + (xq - x).detach(), idx_f.long()

def qat_finetune(model, tr_o, tr_d, tr_c, imgs_t, poses_t, dirs_cam_t, va_idx,
                 K=9, curve="quad", steps=2000, batch=2048, n_samples=32, lr=5e-3,
                 use_l1_entropy=0.0):
    t_vals = torch.linspace(2.84, 5.33, n_samples)
    dt = float((5.33 - 2.84) / (n_samples - 1))
    # Round dt to 2 decimal places (e.g. .08) so submission matches QAT EXACTLY!
    dt_q = round(dt, 2)

    def init_s(t):
        return float(torch.quantile(t.detach().abs(), 0.995).item()) * 1.15 + 1e-4

    # Note: do NOT fold dt into Wo[:,0]! Keep dt_q explicit so Wo[:,0] has full dynamic range!
    sA = nn.Parameter(torch.tensor(max(init_s(model.W0), init_s(model.b0))))
    sB = nn.Parameter(torch.tensor(max(init_s(model.Wh), init_s(model.bh))))
    sW = nn.Parameter(torch.tensor(max(init_s(model.Wo), init_s(model.bo))))
    sS = nn.Parameter(torch.tensor(init_s(model.S)))

    opt = torch.optim.Adam(list(model.parameters()) + [sA, sB, sW, sS], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    def fwd_q(x):
        W0q, _ = quant_ste(model.W0, sA.abs(), K, curve)
        b0q, _ = quant_ste(model.b0, sA.abs(), K, curve)
        Whq, _ = quant_ste(model.Wh, sB.abs(), K, curve)
        bhq, _ = quant_ste(model.bh, sB.abs(), K, curve)
        Woq, _ = quant_ste(model.Wo, sW.abs(), K, curve)
        boq, _ = quant_ste(model.bo, sW.abs(), K, curve)
        x_in = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
        h0 = torch.sin(x_in @ W0q + b0q)
        h = h0
        for _ in range(model.L):
            h = torch.sin(h @ Whq + bhq + h0)
        out = h @ Woq + boq
        return out[..., 0], out[..., 1:]

    def render_q(ro, rd, t_j):
        x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_j.unsqueeze(-1)
        sr, cr = fwd_q(x)
        s = F.relu(sr) * dt_q
        c = torch.sigmoid(cr)
        T_end = torch.exp(-torch.cumsum(s, dim=-1))
        T_prev = torch.cat([torch.ones_like(T_end[..., :1]), T_end[..., :-1]], dim=-1)
        rgb = ((T_prev - T_end).unsqueeze(-1) * c).sum(dim=-2)
        Sq, _ = quant_ste(model.S, sS.abs(), K, curve)
        gain = 1.0 + (ro * Sq).sum(dim=-1, keepdim=True)
        return rgb * F.relu(gain)

    N_tr = tr_o.shape[0]
    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(0, N_tr, (batch,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        pred = render_q(ro, rd, t_vals.expand(batch, n_samples))
        loss = F.mse_loss(pred, gt)
        if use_l1_entropy > 0:
            loss = loss + use_l1_entropy * (model.Wh.abs().mean() + model.Wo.abs().mean())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    with torch.no_grad():
        # Round scales to concise literals BEFORE extracting final indices/eval!
        scales = [round(float(sA.abs().item()), 2),
                  round(float(sB.abs().item()), 2),
                  round(float(sW.abs().item()), 2),
                  round(float(sS.abs().item()), 3)]
        A_t = torch.cat([model.b0.unsqueeze(0), model.W0], dim=0)
        B_t = torch.cat([model.bh.unsqueeze(0), model.Wh], dim=0)
        W_t = torch.cat([model.bo.unsqueeze(0), model.Wo], dim=0)
        S_t = model.S
        _, iA = quant_ste(A_t, torch.tensor(scales[0]), K, curve)
        _, iB = quant_ste(B_t, torch.tensor(scales[1]), K, curve)
        _, iW = quant_ste(W_t, torch.tensor(scales[2]), K, curve)
        _, iS = quant_ste(S_t, torch.tensor(scales[3]), K, curve)
        idxs = torch.cat([iA.reshape(-1), iB.reshape(-1), iW.reshape(-1), iS.reshape(-1)]).numpy().astype(np.int64)

        psnrs = []
        for k in va_idx:
            p = poses_t[k]
            rd = dirs_cam_t @ p[:3, :3].T
            o = p[:3, 3].expand(100, 100, 3)
            # Use exact rounded scales
            sA_r, sB_r, sW_r, sS_r = [torch.tensor(v) for v in scales]
            half = (K - 1) / 2.0
            def dq(ix, sc):
                q = (ix.float() - half) / half
                if curve == "quad": q = q * q.abs()
                elif curve == "cubic": q = q ** 3
                return q * sc
            A_q, B_q, W_q, S_q = dq(iA, sA_r), dq(iB, sB_r), dq(iW, sW_r), dq(iS, sS_r)
            x = o.unsqueeze(-2) + rd.unsqueeze(-2) * t_vals.expand(100, 100, n_samples).unsqueeze(-1)
            x_in = torch.stack([x[..., 0].abs(), x[..., 1], x[..., 2]], dim=-1)
            g = torch.sin(x_in @ A_q[1:] + A_q[0])
            h = g
            for _ in range(model.L):
                h = torch.sin(h @ B_q[1:] + B_q[0] + g)
            out = h @ W_q[1:] + W_q[0]
            s = F.relu(out[..., 0]) * dt_q
            c = torch.sigmoid(out[..., 1:])
            Te = torch.exp(-torch.cumsum(s, dim=-1))
            Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
            rgb = ((Tp - Te).unsqueeze(-1) * c).sum(dim=-2) * F.relu(1.0 + (o * S_q).sum(-1, keepdim=True))
            mse = F.mse_loss(torch.clamp(rgb, 0.0, 1.0), imgs_t[k]).item()
            psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    # Also compute Shannon entropy of idxs!
    cnt = np.bincount(idxs, minlength=K).astype(float)
    pr = cnt[cnt > 0] / len(idxs)
    H_ent = float(-(pr * np.log2(pr)).sum())
    print(f"QAT K={K:2d} {curve:<5s} n={n_samples} dt={dt_q} | scales={scales} | H={H_ent:.2f} b/p | val={np.mean(psnrs):.3f} dB ({np.min(psnrs):.2f}..{np.max(psnrs):.2f}) | {time.perf_counter()-t0:.1f}s")
    return idxs, scales, dt_q, float(np.mean(psnrs)), H_ent

def dequant_np(idxs, K, curve="quad"):
    half = (K - 1) / 2.0
    q = (idxs.astype(np.float32) - half) / half
    if curve == "lin": return q
    if curve == "quad": return q * np.abs(q)
    if curve == "cubic": return q ** 3
    raise ValueError(curve)

def fmt_f(v, digits=3):
    s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    if s.startswith("0."): s = s[1:]
    if s.startswith("-0."): s = "-" + s[2:]
    return s if s else "0"

def make_literal(raw_bytes, prefer_92=False):
    if prefer_92:
        assert all(35 <= b <= 126 for b in raw_bytes)
        if not raw_bytes.endswith(b"\\"):
            return 'rb"' + raw_bytes.decode("ascii") + '"'
    for q in (b'"""', b"'''"):
        if q not in raw_bytes and not raw_bytes.endswith(q[:1]) and not raw_bytes.endswith(b"\\"):
            return "rb" + q.decode("ascii") + raw_bytes.decode("ascii") + q.decode("ascii")
    raise ValueError("Cannot safely quote payload")

def encode_tied_siren(idxs, scales, dt_q, H, L, n_samples, K, curve="quad", codec="auto"):
    P = 4 * H + (H + 1) * H + (H + 1) * 4 + 3
    assert len(idxs) == P
    sA, sB, sW = [fmt_f(s, 2) for s in scales[:3]]
    sS = fmt_f(scales[3], 3)
    dt_s = fmt_f(dt_q, 2)
    half = (K - 1) / 2.0
    half_s = fmt_f(half, 1)
    nA = 4 * H
    nB = nA + (H + 1) * H
    nW = nB + (H + 1) * 4

    pad_idxs = idxs.copy()
    if codec == "auto":
        if K == 95: codec = "b95"
        elif K == 92: codec = "b92"
        elif K == 9: codec = "nonary2"
        elif K == 8: codec = "oct2"
        elif K == 3: codec = "tern4"
        else: codec = "bigint95"

    if codec == "b92":
        raw = bytes(int(v) + 35 for v in pad_idxs)
        lit = make_literal(raw, prefer_92=True)
        dec = f"a=frombuffer({lit},'u1')-35"
    elif codec == "b95":
        raw = bytes(int(v) + 32 for v in pad_idxs)
        lit = make_literal(raw)
        dec = f"a=frombuffer({lit},'u1')-32"
    elif codec == "nonary2":
        # Pack first half in d%9 and second half in d//9 -> saves 7 B via r_[d%9,d//9]!
        if len(pad_idxs) % 2: pad_idxs = np.append(pad_idxs, 0)
        m = len(pad_idxs) // 2
        vals = pad_idxs[:m] + 9 * pad_idxs[m:]
        raw = bytes(int(v) + 35 for v in vals)
        lit = make_literal(raw, prefer_92=True)
        dec = f"d=frombuffer({lit},'u1')-35;a=r_[d%9,d//9]"
    elif codec == "oct2":
        if len(pad_idxs) % 2: pad_idxs = np.append(pad_idxs, 0)
        m = len(pad_idxs) // 2
        vals = pad_idxs[:m] + 8 * pad_idxs[m:]
        raw = bytes(int(v) + 35 for v in vals)
        lit = make_literal(raw, prefer_92=True)
        dec = f"d=frombuffer({lit},'u1')-35;a=r_[d&7,d>>3]"
    elif codec == "tern4":
        while len(pad_idxs) % 4: pad_idxs = np.append(pad_idxs, 0)
        m = len(pad_idxs) // 4
        vals = pad_idxs[:m] + 3*pad_idxs[m:2*m] + 9*pad_idxs[2*m:3*m] + 27*pad_idxs[3*m:]
        raw = bytes(int(v) + 35 for v in vals)
        lit = make_literal(raw, prefer_92=True)
        dec = f"d=frombuffer({lit},'u1')-35;a=r_[d%3,d//3%3,d//9%3,d//27]"
    elif codec == "bigint95":
        n = 0
        for v in reversed(pad_idxs.tolist()):
            n = n * K + int(v)
        digs = []
        while n > 0:
            n, rem = divmod(n, 95)
            digs.append(rem)
        raw = bytes(d + 32 for d in reversed(digs))
        lit = make_literal(raw)
        dec = f"n=0\nfor b in {lit}:n=n*95+b-32\na=[]\nfor _ in[0]*{P}:a+=[n%{K}];n//={K}\na=array(a)"
    elif codec == "rans95":
        counts = np.bincount(pad_idxs, minlength=K).astype(np.float64)
        freqs = np.maximum(1, np.round(counts * 256 / max(1, counts.sum()))).astype(int)
        freqs[int(np.argmax(freqs))] += 256 - int(freqs.sum())
        cum = [0]
        for fv in freqs: cum.append(cum[-1] + int(fv))
        out = []; x = 95 * 256
        for s in reversed(pad_idxs.tolist()):
            fv, cv = int(freqs[s]), cum[s]
            while x >= 9025 * fv:
                out.append(x % 95); x //= 95
            x = (x // fv) * 256 + cv + (x % fv)
        for _ in range(4):
            out.append(x % 95); x //= 95
        raw = bytes(d + 32 for d in reversed(out))
        lit = make_literal(raw)
        if freqs.max() < 95:
            fraw = bytes(int(fv) + 32 for fv in freqs)
            flit = make_literal(fraw)
            F_expr = f"F=frombuffer({flit},'u1')-32"
        else:
            F_expr = f"F={freqs.tolist()}"
        dec = (f"g=iter({lit});x=0;{F_expr};a=[]\n"
               f"for _ in[0]*{P}:\n"
               f" while x<24320:x=x*95+next(g)-32\n"
               f" r=x&255;s=c=0\n"
               f" while c+F[s]<=r:c+=F[s];s+=1\n"
               f" x=(x>>8)*F[s]+r-c;a+=[s]\n"
               f"a=array(a)")
    else:
        raise ValueError(codec)

    # FLOAT-SAFE normalization (never underflows uint8!)
    if curve == "lin":
        norm_expr = f"q=a/{half_s}-1"
    elif curve == "quad":
        norm_expr = f"q=a/{half_s}-1;q*=abs(q)"
    elif curve == "cubic":
        norm_expr = f"q=(a/{half_s}-1)**3"

    unpack = f"A=q[:{nA}].reshape(4,{H})*{sA};B=q[{nA}:{nB}].reshape({H+1},{H})*{sB};W=q[{nB}:{nW}].reshape({H+1},4)*{sW};S=q[{nW}:{P}]*{sS}"
    loop_str = f"for _ in[0]*{L}:" if L > 1 else ""
    src = (
        f"from numpy import*\n"
        f"y,x=mgrid[-50:50,-50:50]\n"
        f"{dec}\n"
        f"{norm_expr};{unpack}\n"
        f"def r(p,f):\n"
        f" c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0;T=1\n"
        f" for t in r_[2.84:5.33:{n_samples}j]:\n"
        f"  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@A[1:]+A[0])\n"
        f"  {loop_str}h=sin(h@B[1:]+B[0]+g)\n"
        f"  q=h@W[1:]+W[0];e=exp(-q[:,:,:1].clip(0)*{dt_s});o+=T*(1-e)/(1+exp(-q[:,:,1:]));T*=e\n"
        f" return o*(1+c@S)\n"
    )
    return src

def polish_indices(idxs, scales, dt_q, H, L, n_samples, K, curve, imgs_np, poses_np, focal,
                   n_passes=1, view_subset=None, full_search=False):
    if view_subset is None:
        view_subset = list(range(0, 90, 6))
    i_g, j_g = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    d_cam = np.stack([(i_g - 50) / focal, -(j_g - 50) / focal, -np.ones_like(i_g)], -1).astype(np.float32)
    t_vals = np.linspace(2.84, 5.33, n_samples).astype(np.float32)
    ds, cs, gts = [], [], []
    for k in view_subset:
        p = poses_np[k]
        ds.append((d_cam[::2, ::2] @ p[:3, :3].T).reshape(-1, 3))
        cs.append(p[:3, 3])
        gts.append(imgs_np[k, ::2, ::2].reshape(-1, 3))
    ds = np.stack(ds, 0); cs = np.stack(cs, 0); gts = np.stack(gts, 0)
    Xs = cs[:, None, None, :] + ds[:, :, None, :] * t_vals[None, None, :, None]
    Xs[..., 0] = np.abs(Xs[..., 0])
    Xs = Xs.astype(np.float32)
    nA = 4 * H; nB = nA + (H + 1) * H; nW = nB + (H + 1) * 4

    def eval_mse(cur_idxs):
        q = dequant_np(cur_idxs, K, curve)
        A = q[:nA].reshape(4, H) * scales[0]
        B = q[nA:nB].reshape(H + 1, H) * scales[1]
        W = q[nB:nW].reshape(H + 1, 4) * scales[2]
        S = q[nW:] * scales[3]
        g = np.sin(Xs @ A[1:] + A[0])
        h = g
        for _ in range(L):
            h = np.sin(h @ B[1:] + B[0] + g)
        out = h @ W[1:] + W[0]
        s = np.maximum(out[..., 0], 0.0) * dt_q
        c = 1.0 / (1.0 + np.exp(-out[..., 1:]))
        Te = np.exp(-np.cumsum(s, axis=-1))
        w = -np.diff(Te, n=1, axis=-1, prepend=1.0)
        rgb = (w[..., None] * c).sum(axis=-2) * (1.0 + cs @ S)[:, None, None]
        return float(np.mean((np.clip(rgb, 0.0, 1.0) - gts) ** 2))

    cur = idxs.copy()
    best_mse = eval_mse(cur)
    print(f"  Polish start: MSE={best_mse:.6f} ({-10*math.log10(best_mse):.3f} dB) on {len(view_subset)} views (50x50)")
    t0 = time.perf_counter()
    moves = 0
    for p_idx in range(n_passes):
        p_moves = 0
        for j in range(len(cur)):
            v0 = int(cur[j])
            best_v = v0
            cands = range(K) if full_search else [v for v in (v0 - 1, v0 + 1) if 0 <= v < K]
            for nv in cands:
                if nv == v0: continue
                cur[j] = nv
                m = eval_mse(cur)
                if m < best_mse - 1e-8:
                    best_mse = m
                    best_v = nv
            cur[j] = best_v
            if best_v != v0:
                p_moves += 1; moves += 1
        print(f"  Pass {p_idx+1}: {-10*math.log10(best_mse):.3f} dB (moves={p_moves}, tot={moves}, {time.perf_counter()-t0:.1f}s)")
        if p_moves == 0:
            break
    return cur

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--K", type=int, default=9)
    ap.add_argument("--curve", default="quad", choices=["lin", "quad", "cubic"])
    ap.add_argument("--codec", default="auto")
    ap.add_argument("--qat-steps", type=int, default=2000)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--l1", type=float, default=0.0)
    ap.add_argument("--polish", type=int, default=0)
    ap.add_argument("--full-search", action="store_true")
    ap.add_argument("--train-all100", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    imgs_t, poses_t, dirs_cam_t, focal = load_data()
    tr_idx = list(range(100)) if args.train_all100 else list(range(90))
    va_idx = list(range(90, 100))
    tr_o, tr_d, tr_c = build_rays(imgs_t, poses_t, dirs_cam_t, tr_idx)

    ck = torch.load(args.ckpt, weights_only=False)
    kw = ck["kw"]
    m = TiedSIREN(**kw)
    m.load_state_dict(ck["state"])
    print(f"Loaded {args.ckpt} (kw={kw}, cont val={ck['val']:.3f} dB, train_views={len(tr_idx)})")

    idxs, scales, dt_q, val_q, H_ent = qat_finetune(
        m, tr_o, tr_d, tr_c, imgs_t, poses_t, dirs_cam_t, va_idx,
        K=args.K, curve=args.curve, steps=args.qat_steps, n_samples=args.n_samples,
        use_l1_entropy=args.l1
    )

    if args.polish > 0:
        idxs = polish_indices(idxs, scales, dt_q, kw["H"], kw["L"], args.n_samples, args.K, args.curve,
                              imgs_t.numpy(), poses_t.numpy(), focal, n_passes=args.polish,
                              full_search=args.full_search)

    # Try encoding with auto + compare rans95 if applicable
    src = encode_tied_siren(idxs, scales, dt_q, kw["H"], kw["L"], args.n_samples, args.K, args.curve, args.codec)
    with open(args.out, "w", encoding="ascii") as fp:
        fp.write(src)
    print(f"Wrote {args.out}: {len(src)} bytes!")

if __name__ == "__main__":
    main()
