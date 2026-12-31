"""Fast RD-QAT trainer for SmolHiFiNeRF (untied, tied, tied2; PE/SIREN/FINER; view-dependent color).
Supports:
  - mode='fp32': pure float32 baseline ablation
  - mode='rd': entropy-bottleneck QAT with automatic dual ascent targeting exact rANS bit budget
  - mode='fixed1': 1 weight/byte base-95 QAT (~6.57 bits/w, 95 levels)
  - mode='fixed2': 2 weights/byte base-95 QAT (e.g. 9x10=90 or 9x9=81 levels, ~3.24 bits/w)
Trains strictly on data/train_data.npz.
"""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import (
    BMIN, BMAX, BCENTER, BHALF, SmolHiFiNeRF,
    ray_aabb_np, load_dataset, render_precomp, eval_views_fast
)
from rans_codec import pack_rans_centered_int


def get_device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def laplace_cdf(x, b):
    return 0.5 * torch.where(x < 0, torch.exp(x / b), 2.0 - torch.exp(-x / b))


class EntropyPrior(nn.Module):
    def __init__(self, init_b0=0.35, init_b1=2.5, init_p0_logit=0.0):
        super().__init__()
        self.log_b0 = nn.Parameter(torch.tensor(math.log(init_b0)))
        self.log_b1 = nn.Parameter(torch.tensor(math.log(init_b1)))
        self.logit_p0 = nn.Parameter(torch.tensor(float(init_p0_logit)))

    def cdf(self, x):
        p0 = torch.sigmoid(self.logit_p0)
        b0 = torch.exp(self.log_b0.clamp(-3.0, 2.0))
        b1 = torch.exp(self.log_b1.clamp(-1.0, 4.0))
        return p0 * laplace_cdf(x, b0) + (1.0 - p0) * laplace_cdf(x, b1)

    def bits(self, q):
        aq = q.abs()
        pmf = (self.cdf(aq + 0.5) - self.cdf(aq - 0.5)).clamp(min=1e-7)
        return -torch.log2(pmf)


def emp_entropy_bits(q_int: np.ndarray) -> float:
    _, counts = np.unique(q_int, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(counts * np.log2(np.maximum(p, 1e-12))))


def prefilter_hit_rays(imgs, rays_o, rays_d, tr_idx, device):
    tr_o = rays_o[tr_idx].reshape(-1, 3)
    tr_d = rays_d[tr_idx].reshape(-1, 3)
    tr_c = imgs[tr_idx].reshape(-1, 3)
    tn, tf, hit = ray_aabb_np(tr_o, tr_d)
    ho = torch.from_numpy(tr_o[hit]).to(device)
    hd = torch.from_numpy(tr_d[hit]).to(device)
    hdn = torch.norm(hd, dim=-1)
    hdu = hd / hdn[:, None]
    htn = torch.from_numpy(tn[hit]).to(device)
    htf = torch.from_numpy(tf[hit]).to(device)
    hc = torch.from_numpy(tr_c[hit]).to(device)
    return ho, hd, hdn, hdu, htn, htf, hc, len(tr_o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", default="pe")
    ap.add_argument("--tie", default="untied")
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--L_pe", type=int, default=6)
    ap.add_argument("--act", default="sin")
    ap.add_argument("--view_mode", default="mlp_direct")
    ap.add_argument("--H_c", type=int, default=16)
    ap.add_argument("--skip_g", type=int, default=1)
    ap.add_argument("--per_step_b", type=int, default=1)
    ap.add_argument("--omega0", type=float, default=15.0)
    ap.add_argument("--omega_h", type=float, default=1.0)
    ap.add_argument("--sigma_act", default="exp")
    ap.add_argument("--N", type=int, default=48)
    ap.add_argument("--N_eval", type=int, default=64)
    ap.add_argument("--mode", default="fp32", choices=["fp32", "rd", "fixed1", "fixed2"])
    ap.add_argument("--q_levels", type=int, default=9)  # for fixed2 (9x9=81 or 9x10)
    ap.add_argument("--target_bits", type=float, default=46500.0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lam_init", type=float, default=1e-8)
    ap.add_argument("--init_step_frac", type=float, default=0.10)
    ap.add_argument("--use_all", type=int, default=0)
    ap.add_argument("--load_fp32", default="")
    ap.add_argument("--save", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()

    imgs, rays_o, rays_d, tr_idx, va_idx, poses, focal = load_dataset(use_all=bool(args.use_all))
    ho, hd, hdn, hdu, htn, htf, hc, total_rays = prefilter_hit_rays(imgs, rays_o, rays_d, tr_idx, device)
    n_rays = ho.shape[0]

    model = SmolHiFiNeRF(
        enc=args.enc, tie=args.tie, H=args.H, depth=args.depth, L_pe=args.L_pe,
        act=args.act, view_mode=args.view_mode, H_c=args.H_c,
        skip_g=bool(args.skip_g), per_step_b=bool(args.per_step_b),
        omega0=args.omega0, omega_h=args.omega_h, sigma_act=args.sigma_act,
    ).to(device)
    if args.load_fp32:
        ckpt = torch.load(args.load_fp32, map_location=device)
        model.load_state_dict(ckpt["state"])
        print(f"Loaded {args.load_fp32} (val={ckpt.get('val_psnr', -1):.2f})")

    n_params = model.n_params()
    print(f"[{args.mode}] {device} enc={args.enc} tie={args.tie} H={args.H} D={args.depth} "
          f"L={args.L_pe} act={args.act} view={args.view_mode} skip_g={args.skip_g} "
          f"params={n_params} N={args.N}/{args.N_eval} all={args.use_all}", flush=True)

    # Phase 1: fp32 warmup / full fp32 run
    warm_steps = args.steps if args.mode == "fp32" else (0 if args.load_fp32 else args.warmup)
    if warm_steps > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
        eta_min = args.lr * (0.02 if args.mode == "fp32" else 0.4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=warm_steps, eta_min=eta_min)
        t0 = time.time()
        va_m = 0.0
        for step in range(1, warm_steps + 1):
            model.train()
            ri = torch.randint(0, n_rays, (args.batch,), device=device)
            pred = render_precomp(model, ho[ri], hd[ri], hdn[ri], hdu[ri], htn[ri], htf[ri],
                                  N=args.N, jitter=True)
            loss = F.mse_loss(pred, hc[ri])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 1000 == 0 or step == warm_steps:
                va_m, va_mn, va_mx = eval_views_fast(model, imgs, rays_o, rays_d, va_idx, device, N=args.N_eval)
                print(f"  [fp32 {step:5d}/{warm_steps}] {time.time()-t0:5.1f}s | "
                      f"val {va_m:.2f} ({va_mn:.2f}..{va_mx:.2f})", flush=True)
        if args.mode == "fp32":
            if args.save:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state": model.state_dict(), "config": model.get_config(),
                            "args": vars(args), "n_params": n_params, "val_psnr": va_m}, args.save)
            return

    # Phase 2: Quantized training (RD, fixed1, fixed2)
    param_list = list(model.named_parameters())
    log_steps = nn.ParameterList()
    with torch.no_grad():
        for name, p in param_list:
            if args.mode == "rd":
                std = float(p.detach().std().item())
                s0 = max(std * args.init_step_frac, 1e-3)
            elif args.mode == "fixed1":
                mx = float(p.detach().abs().max().item())
                s0 = max(mx / 46.0, 1e-4)  # 95 levels -> -47..47
            elif args.mode == "fixed2":
                mx = float(p.detach().abs().max().item())
                half_q = (args.q_levels - 1) / 2.0
                s0 = max(mx / max(half_q, 1.0), 1e-4)
            log_steps.append(nn.Parameter(torch.tensor(math.log(s0), dtype=torch.float32, device=device)))

    prior = EntropyPrior().to(device)
    params_opt = [
        {"params": model.parameters(), "lr": args.lr * 0.4},
        {"params": log_steps.parameters(), "lr": args.lr * 1.5},
    ]
    if args.mode == "rd":
        params_opt.append({"params": prior.parameters(), "lr": 1e-2})
    opt = torch.optim.AdamW(params_opt, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    q_clip = None
    if args.mode == "fixed1":
        q_clip = 47  # 95 levels: -47..47
    elif args.mode == "fixed2":
        q_clip = (args.q_levels - 1) // 2  # e.g. 9 -> -4..4

    def get_qdict(exact=False, use_noise=False):
        qdict = {}
        tb = torch.zeros((), device=device)
        for (name, p), ls in zip(param_list, log_steps):
            s = torch.exp(ls.clamp(-10.0, 2.0))
            u = p / s
            if q_clip is not None:
                if exact:
                    u_hat = torch.round(u).clamp(-q_clip, q_clip)
                else:
                    uc = u.clamp(-q_clip, q_clip)
                    u_hat = uc + (torch.round(uc) - uc).detach()
            else:
                if exact:
                    u_hat = torch.round(u)
                elif use_noise:
                    u_hat = u + (torch.rand_like(u) - 0.5)
                    tb = tb + prior.bits(u_hat).sum()
                else:
                    u_hat = u + (torch.round(u) - u).detach()
                    tb = tb + prior.bits(u + (torch.rand_like(u) - 0.5)).sum()
            qdict[name] = u_hat * s
        return qdict, tb

    def dump_ints():
        out = []
        with torch.no_grad():
            for (name, p), ls in zip(param_list, log_steps):
                s = float(torch.exp(ls.clamp(-10.0, 2.0)).item())
                u = torch.round(p / s)
                if q_clip is not None:
                    u = u.clamp(-q_clip, q_clip)
                out.append(u.cpu().numpy().astype(np.int32).ravel())
        return np.concatenate(out)

    lam = args.lam_init
    t0 = time.time()
    best_va = -1.0
    for step in range(1, args.steps + 1):
        model.train()
        ri = torch.randint(0, n_rays, (args.batch,), device=device)
        use_noise = (args.mode == "rd") and (step < int(args.steps * 0.6))
        qdict, tb = get_qdict(exact=False, use_noise=use_noise)
        # Keep buffers in dict for functional_call
        qdict["bcenter"] = model.bcenter
        qdict["bhalf"] = model.bhalf
        fc = lambda pts, du: torch.func.functional_call(model, qdict, (pts, du))
        pred = render_precomp(model, ho[ri], hd[ri], hdn[ri], hdu[ri], htn[ri], htf[ri],
                              N=args.N, jitter=True, func_call=fc)
        mse = F.mse_loss(pred, hc[ri])
        loss = mse + (lam * tb if args.mode == "rd" else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(log_steps.parameters()), 1.0)
        opt.step()
        sched.step()

        if args.mode == "rd" and step % 200 == 0:
            emp = emp_entropy_bits(dump_ints())
            ratio = emp / args.target_bits
            if ratio > 1.01:
                lam *= min(1.35, 1.0 + 0.8 * (ratio - 1.0))
            elif ratio < 0.99:
                lam *= max(0.70, 1.0 - 0.8 * (1.0 - ratio))
            lam = float(np.clip(lam, 1e-10, 1e-4))

        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                qdict_e, _ = get_qdict(exact=True)
                qdict_e["bcenter"] = model.bcenter
                qdict_e["bhalf"] = model.bhalf
                fc_e = lambda pts, du: torch.func.functional_call(model, qdict_e, (pts, du))
                va_m, va_mn, va_mx = eval_views_fast(model, imgs, rays_o, rays_d, va_idx, device,
                                                     N=args.N_eval, func_call=fc_e)
            all_q = dump_ints()
            emp = emp_entropy_bits(all_q)
            z0 = float(np.mean(all_q == 0))
            qmax = int(np.max(np.abs(all_q)))
            print(f"  [{args.mode} {step:5d}/{args.steps}] {time.time()-t0:5.1f}s | "
                  f"valQ {va_m:.2f} ({va_mn:.2f}..{va_mx:.2f}) | "
                  f"emp={emp:.0f}b ({emp/math.log2(95):.0f}B, {emp/n_params:.2f}b/w) | "
                  f"z0={z0*100:.1f}% max={qmax} lam={lam:.2e}", flush=True)
            ok = (args.mode != "rd") or (emp <= args.target_bits * 1.015)
            if args.save and (step == args.steps or (ok and va_m > best_va)):
                if ok:
                    best_va = va_m
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "state": model.state_dict(),
                    "log_steps": [float(ls.item()) for ls in log_steps],
                    "config": model.get_config(),
                    "args": vars(args),
                    "n_params": n_params,
                    "val_psnr": va_m,
                    "emp_bits": emp,
                    "qmax": qmax,
                }, args.save)

    if args.save and args.mode == "rd":
        all_q = dump_ints()
        f_b, s_b, rad, _ = pack_rans_centered_int(all_q)
        print(f"rANS check: freq={len(f_b)}B + stream={len(s_b)}B = {len(f_b)+len(s_b)}B (rad={rad})", flush=True)


if __name__ == "__main__":
    main()
