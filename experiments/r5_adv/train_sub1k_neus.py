#!/usr/bin/env python3
"""Round 5 Zero-Symmetry Sub-1 KB (< 1,000 B) Back-to-Front NeuS TiedSIREN + 3-Pass ASCII Polisher.

Uses overflow-free exact NeuS ratio:
  v = tanh(a) + 1   (strictly in [0, 2], zero overflow/NaN!)
  e = min(1, (u + 1e-4) / (v + 1e-4))
  u = v
  o = o * e + (1 - e) / (1 + exp(b))
with u=2 init, back-to-front t in [5.3 -> 2.8], ZERO abs( anywhere!
STRICTLY trains on data/train_data.npz (never reads tiny_nerf_data.npz).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT / "data" / "train_data.npz"


def load_data(center: float = 49.5):
    d = np.load(DATA_PATH)
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dirs_cam = np.stack([(ig - center) / focal, -(jg - center) / focal, -np.ones_like(ig)], -1).astype(np.float32)
    return torch.tensor(imgs), torch.tensor(poses), torch.tensor(dirs_cam), focal


def build_rays(imgs_t, poses_t, dirs_cam_t, idxs):
    os_l, ds_l, cs_l = [], [], []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        os_l.append(p[:3, 3].expand(100, 100, 3).reshape(-1, 3))
        ds_l.append(rd.reshape(-1, 3))
        cs_l.append(imgs_t[k].reshape(-1, 3))
    return torch.cat(os_l), torch.cat(ds_l), torch.cat(cs_l)


def ste_quant(q, div, off):
    b = torch.clamp(torch.round((q + off) * div), 35.0, 126.0)
    q_q = b / div - off
    return q + (q_q - q).detach()


def quant_bytes(q_np, div, off):
    b = np.clip(np.rint((q_np + off) * div), 35, 126).astype(np.int64)
    if b.reshape(-1)[-1] == 92:
        b.reshape(-1)[-1] = 91 if ((q_np.reshape(-1)[-1] + off) * div < 92) else 93
    return b


def render_neus_btf(q, ro, rd, t_btf, S, H, L, w0_mul=3.0, use_gain=True, sdf_bias=1.0):
    """Exact vectorized equivalent of back-to-front NeuS loop:
       o,u=0,2; for t in r_[5.3:2.8:Nj]: ... v=tanh(a+sdf_bias)+1; e=min(1,(u+1e-4)/(v+1e-4)); u=v; o=o*e+(1-e)/(1+exp(b))
    """
    x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_btf.unsqueeze(-1)
    g = torch.sin(x @ q[5:8] * w0_mul + q[4])
    h = g
    for _ in range(L):
        h = torch.sin(h @ q[9:] + q[8] + g)
    u = h @ q[:4].T
    a, b = u[..., 0], u[..., 1:]
    v = torch.tanh(a + sdf_bias) + 1.0
    u_far = torch.cat([torch.full_like(v[..., :1], 2.0), v[..., :-1]], dim=-1)
    e = torch.clamp((u_far + 1e-4) / (v + 1e-4), 0.0, 1.0)
    alpha = 1.0 - e
    # Exact back-to-front accumulation via flipped cumprod
    e_ftb = e.flip(-1)
    a_ftb = alpha.flip(-1)
    c_ftb = torch.cumprod(e_ftb, dim=-1)
    Tp_ftb = torch.cat([torch.ones_like(c_ftb[..., :1]), c_ftb[..., :-1]], dim=-1)
    w_btf = (Tp_ftb * a_ftb).flip(-1)
    rgb = (w_btf.unsqueeze(-1) * torch.sigmoid(-b)).sum(dim=-2)
    acc = w_btf.sum(dim=-1)
    if use_gain:
        rgb = rgb * F.relu(1.0 + (ro * S).sum(dim=-1, keepdim=True))
    return rgb, acc


@torch.no_grad()
def eval_views(q, S, imgs_t, poses_t, dirs_cam_t, idxs, H, L, t_near, t_far, n_s, w0_mul=3.0, use_gain=True, sdf_bias=1.0):
    t_btf = torch.linspace(t_far, t_near, n_s)
    psnrs = []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        o = p[:3, 3].expand(100, 100, 3)
        rgb, _ = render_neus_btf(q, o, rd, t_btf.expand(100, 100, n_s), S, H, L, w0_mul=w0_mul, use_gain=use_gain, sdf_bias=sdf_bias)
        mse = F.mse_loss(rgb.clamp(0.0, 1.0), imgs_t[k]).item()
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def fmt_num(v: float) -> str:
    if v == int(v):
        return str(int(v))
    s = f"{v:.4g}"
    if s.startswith("0."): s = s[1:]
    elif s.startswith("-0."): s = "-" + s[2:]
    return s


def build_sub(b_flat, H, L, div, off, w0_mul=3.0, t_near=2.8, t_far=5.3, n_s=32, S_expr="", sdf_bias=1.0):
    assert len(b_flat) == (H + 9) * H
    assert np.all((b_flat >= 35) & (b_flat <= 126)) and b_flat[-1] != 92
    lit = 'rb"' + bytes(int(v) for v in b_flat).decode("ascii") + '"'
    div_s, off_s = fmt_num(div), fmt_num(off)
    w0_s = f"*{fmt_num(w0_mul)}" if w0_mul != 1.0 else ""
    ret = f"return o.T*(1+c@{S_expr})" if S_expr else "return o.T"
    sb_s = f"+{fmt_num(sdf_bias)}" if sdf_bias > 0 else (fmt_num(sdf_bias) if sdf_bias < 0 else "")
    code = f"""from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*{lit}].reshape({H+9},{H})/{div_s}-{off_s}
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o,u=0,2
 for t in r_[{fmt_num(t_far)}:{fmt_num(t_near)}:{n_s}j]:
  h=g=sin((c+d*t)@q[5:8]{w0_s}+q[4])
  for _ in' '*{L}:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;v=tanh(a{sb_s})+1;e=minimum(1,(u+1e-4)/(v+1e-4));u=v;o=o*e+(1-e)/(1+exp(b))
 {ret}"""
    assert "abs(" not in code
    return code


def polish_ascii(b_init: np.ndarray, S: torch.Tensor, tr_o, tr_d, tr_c, args, max_passes: int = 3, sample_n: int = 40000):
    """3-pass greedy coordinate ascent directly on printable ASCII bytes 35..126."""
    rng = np.random.default_rng(args.seed + 7)
    b = b_init.reshape(-1).copy()
    sub_idx = rng.choice(len(tr_o), size=min(sample_n, len(tr_o)), replace=False)
    ro = tr_o[sub_idx]; rd = tr_d[sub_idx]; gt = tr_c[sub_idx]
    t_btf = torch.linspace(args.t_far, args.t_near, args.n_s).expand(len(ro), args.n_s)
    H, L = args.H, args.L
    div, off = args.div, args.off

    def loss_of(b_vec: np.ndarray) -> float:
        with torch.no_grad():
            qt = torch.from_numpy((b_vec.astype(np.float32) / div - off).reshape(H + 9, H))
            pr, _ = render_neus_btf(qt, ro, rd, t_btf, S, H, L, w0_mul=args.w0_mul, use_gain=not args.no_gain, sdf_bias=args.sdf_bias)
            return float(F.mse_loss(pr.clamp(0.0, 1.0), gt).item())

    cur = loss_of(b)
    print(f"  [polish] start MSE={cur:.6f} ({-10*math.log10(max(cur,1e-10)):.3f} dB)", flush=True)
    n_tot = len(b)
    for ps in range(1, max_passes + 1):
        changed = 0
        order = rng.permutation(n_tot)
        t_p = time.perf_counter()
        for idx in order:
            if idx == n_tot - 1:
                continue  # avoid trailing backslash
            orig = int(b[idx])
            best_v = orig; best_l = cur
            for delta in (-1, 1):
                nv = orig + delta
                if 35 <= nv <= 126:
                    b[idx] = nv
                    nl = loss_of(b)
                    if nl < best_l:
                        best_l = nl; best_v = nv
            b[idx] = best_v
            if best_v != orig:
                cur = best_l; changed += 1
        print(f"  [polish] pass {ps}: changed={changed}/{n_tot} | MSE={cur:.6f} ({-10*math.log10(max(cur,1e-10)):.3f} dB) | {time.perf_counter()-t_p:.1f}s", flush=True)
        if changed == 0:
            break
    return b.reshape(H + 9, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=21)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--div", type=float, default=40.0)
    ap.add_argument("--off", type=float, default=2.0)
    ap.add_argument("--w0-mul", type=float, default=3.0)
    ap.add_argument("--t-near", type=float, default=2.8)
    ap.add_argument("--t-far", type=float, default=5.3)
    ap.add_argument("--n-s", type=int, default=32)
    ap.add_argument("--sdf-bias", type=float, default=1.0)
    ap.add_argument("--sil-lam", type=float, default=0.002)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--qat-frac", type=float, default=0.72)
    ap.add_argument("--no-gain", action="store_true")
    ap.add_argument("--full-train", action="store_true")
    ap.add_argument("--polish", action="store_true")
    ap.add_argument("--polish-passes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-count", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--out-sub", required=True)
    ap.add_argument("--save-ckpt", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    imgs_t, poses_t, dirs_cam_t, focal = load_data()
    if args.full_train:
        tr_idxs = list(range(100)); va_idxs = list(range(0, 100, 10))
    else:
        tr_idxs = list(range(100 - args.val_count)); va_idxs = list(range(100 - args.val_count, 100))

    tr_o, tr_d, tr_c = build_rays(imgs_t, poses_t, dirs_cam_t, tr_idxs)
    fg_flag = (tr_c.max(-1).values > 0.02).float()
    bg_flag = 1.0 - fg_flag
    N_tr = len(tr_o)

    g = torch.Generator().manual_seed(args.seed)
    q_init = torch.zeros(args.H + 9, args.H)
    w0_r = min(1.0, 4.5 / (3.0 * args.w0_mul))
    q_init[5:8].uniform_(-w0_r, w0_r, generator=g)
    q_init[4].uniform_(-0.2, 0.2, generator=g)
    wh_r = math.sqrt(6.0 / args.H)
    q_init[9:].uniform_(-wh_r, wh_r, generator=g)
    q_init[:4].uniform_(-math.sqrt(6.0 / args.H) * 0.8, math.sqrt(6.0 / args.H) * 0.8, generator=g)
    q = nn.Parameter(q_init)
    S = nn.Parameter(torch.tensor([0.033, -0.037, 0.093]), requires_grad=not args.no_gain)
    params = [q] if args.no_gain else [q, S]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    t_base = torch.linspace(args.t_far, args.t_near, args.n_s)
    dt = (args.t_far - args.t_near) / args.n_s
    q_min, q_max = 35.0 / args.div - args.off, 126.0 / args.div - args.off
    qat_start = int(args.steps * args.qat_frac)
    best_q = -1.0; best_b = None; best_S = S.detach().clone()
    t0 = time.perf_counter()

    for step in range(args.steps):
        idx = torch.randint(0, N_tr, (args.batch,))
        ro, rd, gt = tr_o[idx], tr_d[idx], tr_c[idx]
        if step < args.steps - max(300, args.steps // 10):
            t_j = t_base + (torch.rand(args.batch, args.n_s) - 0.5) * dt
        else:
            t_j = t_base.expand(args.batch, args.n_s)
        use_qat = step >= qat_start
        q_eff = ste_quant(q, args.div, args.off) if use_qat else q
        pred, acc = render_neus_btf(q_eff, ro, rd, t_j, S, args.H, args.L, w0_mul=args.w0_mul, use_gain=not args.no_gain, sdf_bias=args.sdf_bias)
        loss = F.mse_loss(pred, gt)
        if args.sil_lam > 0:
            loss = loss + args.sil_lam * (((1.0 - acc) * fg_flag[idx]) ** 2).mean() + args.sil_lam * 0.5 * ((acc * bg_flag[idx]) ** 2).mean()
        if not use_qat:
            loss = loss + 1e-4 * (F.relu(q - q_max).pow(2).sum() + F.relu(q_min - q).pow(2).sum())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if not use_qat:
            q.data.clamp_(q_min - 0.12, q_max + 0.12)
        sched.step()

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            b_q = quant_bytes(q.detach().numpy(), args.div, args.off)
            q_dq = torch.tensor(b_q.astype(np.float32) / args.div - args.off)
            fm, _, _ = eval_views(q.detach(), S.detach(), imgs_t, poses_t, dirs_cam_t, va_idxs, args.H, args.L, args.t_near, args.t_far, args.n_s, args.w0_mul, not args.no_gain, args.sdf_bias)
            qm, qmin, qmax = eval_views(q_dq, S.detach(), imgs_t, poses_t, dirs_cam_t, va_idxs, args.H, args.L, args.t_near, args.t_far, args.n_s, args.w0_mul, not args.no_gain, args.sdf_bias)
            print(f"  [{step+1:5d}/{args.steps} {'QAT' if use_qat else 'FP '}] fp={fm:5.2f} dB | q={qm:5.2f} dB ({qmin:.2f}..{qmax:.2f}) | {time.perf_counter()-t0:5.1f}s", flush=True)
            if qm > best_q or args.full_train:
                if args.full_train and step == args.steps - 1:
                    best_q = qm; best_b = b_q.copy(); best_S = S.detach().clone()
                elif not args.full_train and qm > best_q:
                    best_q = qm; best_b = b_q.copy(); best_S = S.detach().clone()

    if args.polish:
        best_b = polish_ascii(best_b, best_S, tr_o, tr_d, tr_c, args, max_passes=args.polish_passes)
        q_dq = torch.tensor(best_b.astype(np.float32) / args.div - args.off)
        pm, pmin, pmax = eval_views(q_dq, best_S, imgs_t, poses_t, dirs_cam_t, va_idxs, args.H, args.L, args.t_near, args.t_far, args.n_s, args.w0_mul, not args.no_gain, args.sdf_bias)
        print(f"  [after polish] {pm:.3f} dB ({pmin:.2f}..{pmax:.2f})", flush=True)
        best_q = pm

    def fc(v):
        s = f"{v:.3f}".rstrip("0").rstrip(".")
        if s.startswith("0."): s = s[1:]
        elif s.startswith("-0."): s = "-" + s[2:]
        return s

    S_str = "" if args.no_gain else f"[{fc(best_S[0].item())},{fc(best_S[1].item())},{fc(best_S[2].item())}]"
    code = build_sub(best_b.reshape(-1), args.H, args.L, args.div, args.off, args.w0_mul, args.t_near, args.t_far, args.n_s, S_str, args.sdf_bias)
    Path(args.out_sub).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_sub).write_text(code, encoding="ascii")
    if args.save_ckpt:
        Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"args": vars(args), "b": best_b, "S": best_S, "val_q": best_q}, args.save_ckpt)
    print(f"DONE s1k_neus: q={best_q:.3f} dB | bytes={len(code)} (w={(args.H+9)*args.H}, code={len(code)-(args.H+9)*args.H}) | S={S_str or 'NONE'} | {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
