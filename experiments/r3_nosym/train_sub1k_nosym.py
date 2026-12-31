#!/usr/bin/env python3
"""Zero-symmetry sub-1 KB pure-NeRF TiedSIREN trainer (with optional alt W/W.T & teacher distillation).

STRICTLY trains on data/train_data.npz ONLY (never reads tiny_nerf_data.npz).
NO abs(x) symmetry anywhere!
Row layout: q = [sig (1), rgb (3), b0 (1), W0 (3), bh (1), Wh (H)]  shape (H+9, H)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT / "data" / "train_data.npz"
sys.path.insert(0, str(ROOT / "experiments" / "hq_final"))


def load_data(center: float = 49.5):
    d = np.load(DATA_PATH)
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    ig, jg = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dirs_cam = np.stack(
        [(ig - center) / focal, -(jg - center) / focal, -np.ones_like(ig)], -1
    ).astype(np.float32)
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
    b = q * div + off * div
    b_r = torch.clamp(torch.round(b), 35.0, 126.0)
    q_q = b_r / div - off
    return q + (q_q - q).detach()


def quant_bytes(q_np, div, off):
    b = np.clip(np.rint((q_np + off) * div), 35, 126).astype(np.int64)
    if b.reshape(-1)[-1] == 92:
        b.reshape(-1)[-1] = 91 if ((q_np.reshape(-1)[-1] + off) * div < 92) else 93
    return b


def eval_render_nosym(q, ro, rd, t_vals, S, H, L, mode="sig", w0_mul=2.0, s_div=4.0,
                      alt_wt=False, use_skip=True, use_gain=True):
    # Pure signed 3D coordinates — ZERO abs(x) symmetry!
    x = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_vals.unsqueeze(-1)
    b0 = q[4]
    W0 = q[5:8]
    bh = q[8]
    Wh = q[9:]
    Wo = q[:4]
    g = torch.sin(x @ W0 * w0_mul + b0)
    h = g
    for k in range(L):
        Wm = Wh.T if (alt_wt and (k & 1)) else Wh
        h = torch.sin(h @ Wm + bh + (g if use_skip else 0.0))
    u = h @ Wo.T
    u0, ur = u[..., 0], u[..., 1:]

    if mode == "relu":
        s = F.relu(u0) / s_div
        c = torch.sigmoid(-ur)
        Te = torch.exp(-torch.cumsum(s, dim=-1))
        Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
        rgb = ((Tp - Te).unsqueeze(-1) * c).sum(dim=-2)
    else:  # sig (fused back-to-front single sigmoid!)
        a = torch.sigmoid(-u0)
        c = torch.sigmoid(-ur)
        log_om = -F.softplus(-u0)
        Te = torch.exp(torch.cumsum(log_om, dim=-1))
        Tp = torch.cat([torch.ones_like(Te[..., :1]), Te[..., :-1]], dim=-1)
        rgb = ((Tp * a).unsqueeze(-1) * c).sum(dim=-2)

    if use_gain:
        rgb = rgb * F.relu(1.0 + (ro * S).sum(dim=-1, keepdim=True))
    return rgb


@torch.no_grad()
def eval_views(q, S, imgs_t, poses_t, dirs_cam_t, idxs, H, L, t_near, t_far, n_s, **kw):
    t_vals = torch.linspace(t_near, t_far, n_s)
    psnrs = []
    for k in idxs:
        p = poses_t[k]
        rd = dirs_cam_t @ p[:3, :3].T
        o = p[:3, 3].expand(100, 100, 3)
        rgb = eval_render_nosym(q, o, rd, t_vals.expand(100, 100, n_s), S, H, L, **kw)
        mse = F.mse_loss(rgb.clamp(0.0, 1.0), imgs_t[k]).item()
        psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def fmt_num(v: float) -> str:
    if v == int(v):
        return str(int(v))
    s = f"{v:.4g}"
    if s.startswith("0."): s = s[1:]
    elif s.startswith("-0."): s = "-" + s[2:]
    return s


def build_submission_nosym(b_flat, H, L, div, off, mode="sig", w0_mul=2.0, s_div=4.0,
                           t_near=2.8, t_far=5.3, n_s=32, S_expr="", alt_wt=False,
                           center=49.5, use_skip=True):
    assert len(b_flat) == (H + 9) * H
    assert np.all((b_flat >= 35) & (b_flat <= 126))
    assert b_flat[-1] != 92
    lit = 'rb"' + bytes(int(v) for v in b_flat).decode("ascii") + '"'
    div_s, off_s = fmt_num(div), fmt_num(off)
    w0_s = f"*{fmt_num(w0_mul)}" if w0_mul != 1.0 else ""
    skip_def = "h=g=" if use_skip else "h="
    skip_add = "+g" if use_skip else ""

    if alt_wt:
        loop_line = f"for k in range({L}):h=sin(h@(q[9:].T if k&1 else q[9:])+q[8]{skip_add})"
    else:
        loop_line = f"for _ in' '*{L}:h=sin(h@q[9:]+q[8]{skip_add})"

    if mode == "relu":
        sd_s = f"/{fmt_num(s_div)}" if s_div != 1.0 else ""
        out_line = f"a,*b=(h@q[:4].T).T;e=exp(-a.clip(0){sd_s});o=o*e+(1-e)/(1+exp(b))"
        o_init = "o=0"
    else:
        out_line = "a,*b=(1/(1+exp(h@q[:4].T))).T;o=o+(b-o)*a"
        o_init = "o=y*0"

    mg = "y,x=mgrid[-50:50,-50:50]+.5" if abs(center - 49.5) < 1e-4 else "y,x=mgrid[-50:50,-50:50]"
    ret = f"return o.T*(1+c@{S_expr})" if S_expr else "return o.T"
    t_expr = f"r_[{fmt_num(t_far)}:{fmt_num(t_near)}:{n_s}j]"

    # Note: ZERO abs(x) anywhere!
    return f"""from numpy import*
{mg}
q=r_[*{lit}].reshape({H+9},{H})/{div_s}-{off_s}
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;{o_init}
 for t in {t_expr}:
  {skip_def}sin((c+d*t)@q[5:8]{w0_s}+q[4])
  {loop_line}
  {out_line}
 {ret}"""


def load_teacher(ckpt_path: str):
    import train_hq as TH
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    t = TH.SmolHQNeRF(
        arch=a["arch"], H=a["H"], L=a["L"], sym=a["sym"], use_view=a.get("use_view", False),
        w0=a["w0"], k_io=95, k_hid=95, n_blocks=a.get("n_blocks", 2), n_iters_per_block=a.get("n_iters", 2),
    )
    t.load_state_dict(ck["state"])
    t.eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r3_s1k")
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--mode", choices=["relu", "sig"], default="sig")
    ap.add_argument("--div", type=float, default=35.0)
    ap.add_argument("--off", type=float, default=2.3)
    ap.add_argument("--w0-mul", type=float, default=3.0)
    ap.add_argument("--s-div", type=float, default=4.0)
    ap.add_argument("--wh-scale", type=float, default=1.0)
    ap.add_argument("--alt-wt", action="store_true")
    ap.add_argument("--no-gain", action="store_true")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--center", type=float, default=49.5)
    ap.add_argument("--t-near", type=float, default=2.8)
    ap.add_argument("--t-far", type=float, default=5.3)
    ap.add_argument("--n-s", type=int, default=32)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.0e-2)
    ap.add_argument("--qat-frac", type=float, default=0.72)
    ap.add_argument("--teacher", type=str, default="")
    ap.add_argument("--distill-w", type=float, default=0.0)
    ap.add_argument("--full-train", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-ckpt", required=True)
    ap.add_argument("--out-sub", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    imgs_t, poses_t, dirs_cam_t, focal = load_data(center=args.center)
    if args.full_train:
        tr_idxs = list(range(100))
        va_idxs = list(range(0, 100, 10))
    else:
        tr_idxs = list(range(94))
        va_idxs = list(range(94, 100))

    tr_o, tr_d, tr_c = build_rays(imgs_t, poses_t, dirs_cam_t, tr_idxs)
    N_tr = tr_o.shape[0]

    g = torch.Generator().manual_seed(args.seed)
    q_init = torch.zeros(args.H + 9, args.H)
    w0_r = min(1.0, 4.5 / (3.0 * args.w0_mul))
    q_init[5:8].uniform_(-w0_r, w0_r, generator=g)
    q_init[4].uniform_(-0.2, 0.2, generator=g)
    wh_r = math.sqrt(6.0 / args.H) * args.wh_scale
    q_init[9:].uniform_(-wh_r, wh_r, generator=g)
    q_init[:4].uniform_(-math.sqrt(6.0 / args.H) * 0.8, math.sqrt(6.0 / args.H) * 0.8, generator=g)
    q = nn.Parameter(q_init)
    S = nn.Parameter(torch.tensor([0.04, -0.02, 0.08]), requires_grad=not args.no_gain)
    params = [q] if args.no_gain else [q, S]

    teacher = load_teacher(args.teacher) if (args.teacher and args.distill_w > 0) else None
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    t_base = torch.linspace(args.t_near, args.t_far, args.n_s)
    dt = (args.t_far - args.t_near) / args.n_s
    q_min, q_max = 35.0 / args.div - args.off, 126.0 / args.div - args.off
    kw = dict(mode=args.mode, w0_mul=args.w0_mul, s_div=args.s_div,
              alt_wt=args.alt_wt, use_skip=not args.no_skip, use_gain=not args.no_gain)

    best_q = -1.0
    best_b = None
    best_S = S.detach().clone()
    best_qf = q.detach().clone()
    qat_start = int(args.steps * args.qat_frac)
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
        pred = eval_render_nosym(q_eff, ro, rd, t_j, S, args.H, args.L, **kw)
        loss = F.mse_loss(pred, gt)

        if teacher is not None:
            with torch.no_grad():
                x_p = ro.unsqueeze(-2) + rd.unsqueeze(-2) * t_j.unsqueeze(-1)
                vn = rd / torch.linalg.norm(rd, dim=-1, keepdim=True).clamp(min=1e-6)
                vd_t = vn.unsqueeze(-2).expand(args.batch, args.n_s, 3)
                out_t = teacher.forward_pts(x_p, vd_t, qmode="fp")
                dt_r = ((args.t_far - args.t_near) / args.n_s) * torch.linalg.norm(rd, dim=-1)
                st = F.softplus(out_t[..., 0]) * dt_r[:, None]
                ct = torch.cumsum(st, dim=-1)
                wt = torch.exp(-(ct - st)) * (1.0 - torch.exp(-st))
                rgb_t = (wt.unsqueeze(-1) * torch.sigmoid(out_t[..., 1:])).sum(dim=-2)
            loss = loss + args.distill_w * F.mse_loss(pred, rgb_t)

        if not use_qat:
            over = F.relu(q - q_max).pow(2).sum() + F.relu(q_min - q).pow(2).sum()
            loss = loss + 1e-4 * over

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if not use_qat:
            q.data.clamp_(q_min - 0.12, q_max + 0.12)
        sched.step()

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            b_q = quant_bytes(q.detach().numpy(), args.div, args.off)
            q_dq = torch.tensor(b_q.astype(np.float32) / args.div - args.off)
            fm, _, _ = eval_views(q.detach(), S.detach(), imgs_t, poses_t, dirs_cam_t, va_idxs, args.H, args.L, args.t_near, args.t_far, args.n_s, **kw)
            qm, qmin, qmax = eval_views(q_dq, S.detach(), imgs_t, poses_t, dirs_cam_t, va_idxs, args.H, args.L, args.t_near, args.t_far, args.n_s, **kw)
            tag = "QAT" if use_qat else "FP "
            print(f"  [{step+1:5d}/{args.steps} {tag}] float={fm:5.2f} dB | quant={qm:5.2f} dB ({qmin:.2f}..{qmax:.2f}) | {time.perf_counter()-t0:5.1f}s", flush=True)
            if qm > best_q:
                best_q = qm; best_b = b_q.copy(); best_S = S.detach().clone(); best_qf = q.detach().clone()

    def fc(v):
        s = f"{v:.3f}".rstrip("0").rstrip(".")
        if s.startswith("0."): s = s[1:]
        elif s.startswith("-0."): s = "-" + s[2:]
        return s

    S_str = "" if args.no_gain else f"[{fc(best_S[0].item())},{fc(best_S[1].item())},{fc(best_S[2].item())}]"
    code = build_submission_nosym(
        best_b.reshape(-1), args.H, args.L, args.div, args.off,
        mode=args.mode, w0_mul=args.w0_mul, s_div=args.s_div,
        t_near=args.t_near, t_far=args.t_far, n_s=args.n_s,
        S_expr=S_str, alt_wt=args.alt_wt, center=args.center, use_skip=not args.no_skip,
    )
    Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"args": vars(args), "q_float": best_qf, "b": best_b, "S": best_S, "S_expr": S_str, "val_q": best_q}, args.save_ckpt)
    Path(args.out_sub).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_sub).write_text(code, encoding="ascii")
    print(f"DONE {args.tag}: best_q={best_q:.3f} dB | bytes={len(code)} (w={(args.H+9)*args.H}, code={len(code)-(args.H+9)*args.H}) | S={S_str or 'NONE'} | {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
