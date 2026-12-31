"""Rate-Distortion Entropy-Bottleneck QAT trainer for Pure Coordinate-MLP NeRF.
Uses exact straight-through rounding + learnable per-tensor step sizes + 2-Laplace mixture prior
with automatic dual-ascent targeting exact bit budget for radix-95 rANS (< 7,977 B).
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

from train_exp import (
    BMIN, BMAX, BCENTER, BHALF, get_device, load_rays, ray_aabb, PureNeRF, render_rays, eval_views
)
from rans_codec import pack_rans_centered_int


def laplace_cdf(x, b):
    # CDF of Laplace(0, b): 0.5 * exp(x/b) if x < 0 else 1 - 0.5 * exp(-x/b)
    return 0.5 * torch.where(x < 0, torch.exp(x / b), 2.0 - torch.exp(-x / b))


class EntropyPrior(nn.Module):
    """Differentiable symmetric 2-component Laplace mixture prior (spike + slab)."""
    def __init__(self, init_b0=0.4, init_b1=3.0, init_p0_logit=0.0):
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
        # Probability mass of integer bin [q - 0.5, q + 0.5]
        # Numerically stable: compute tail symmetrically on |q|
        aq = q.abs()
        pmf = (self.cdf(aq + 0.5) - self.cdf(aq - 0.5)).clamp(min=1e-7)
        return -torch.log2(pmf)


def compute_empirical_entropy_bits(q_int: np.ndarray) -> float:
    _, counts = np.unique(q_int, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(counts * np.log2(np.maximum(p, 1e-12))))


class QuantPureNeRF(nn.Module):
    """Wraps PureNeRF with per-tensor learnable quantization step sizes and STE rounding."""
    def __init__(self, base: PureNeRF, init_step_frac=0.05):
        super().__init__()
        self.base = base
        self.names = []
        self.log_steps = nn.ParameterList()
        for name, p in base.named_parameters():
            self.names.append(name)
            std = float(p.detach().std().item())
            s0 = max(std * init_step_frac, 1e-3)
            self.log_steps.append(nn.Parameter(torch.tensor(math.log(s0), dtype=torch.float32)))
        self.prior = EntropyPrior()

    def get_quant_dict(self, use_noise=False):
        qdict = {}
        total_bits = torch.zeros((), device=next(self.parameters()).device)
        for (name, p), ls in zip(self.base.named_parameters(), self.log_steps):
            s = torch.exp(ls.clamp(-10.0, 2.0))
            u = p / s
            if use_noise:
                u_hat = u + (torch.rand_like(u) - 0.5)
            else:
                u_hat = u + (torch.round(u) - u).detach()
            # Keep total_bits computed on u (relaxed) or u_hat via noise
            u_rate = u + (torch.rand_like(u) - 0.5)
            total_bits = total_bits + self.prior.bits(u_rate).sum()
            qdict[name] = u_hat * s
        return qdict, total_bits

    def get_integer_arrays(self):
        """Return exact rounded int32 arrays and float32 step sizes for export."""
        ints = []
        steps = []
        with torch.no_grad():
            for (name, p), ls in zip(self.base.named_parameters(), self.log_steps):
                s = float(torch.exp(ls.clamp(-10.0, 2.0)).item())
                q = torch.round(p / s).cpu().numpy().astype(np.int32)
                ints.append((name, q, s))
                steps.append(s)
        return ints, steps

    def forward_quant(self, x, d_unit, use_noise=False):
        qdict, total_bits = self.get_quant_dict(use_noise=use_noise)
        # Functional forward using base architecture specs!
        # Temporarily copy? No, cleaner: use torch.func.functional_call!
        sigma, rgb = torch.func.functional_call(self.base, qdict, (x, d_unit))
        return sigma, rgb, total_bits

    def forward_exact_ints(self, x, d_unit):
        qdict = {}
        with torch.no_grad():
            for (name, p), ls in zip(self.base.named_parameters(), self.log_steps):
                s = torch.exp(ls.clamp(-10.0, 2.0))
                qdict[name] = torch.round(p / s) * s
            return torch.func.functional_call(self.base, qdict, (x, d_unit))


def render_rays_q(qmodel, o, d, N=64, use_aabb=True, jitter=False, chunk=8192, use_noise=False, exact=False):
    R = o.shape[0]
    device = o.device
    d_norm = torch.norm(d, dim=-1, keepdim=True)
    d_unit = d / d_norm
    out_rgb = torch.zeros((R, 3), dtype=torch.float32, device=device)

    if use_aabb:
        bmin = torch.tensor(BMIN, device=device)
        bmax = torch.tensor(BMAX, device=device)
        tn, tf, hit = ray_aabb(o, d, bmin, bmax, t_min_clip=0.5)
        if not hit.any():
            return out_rgb, torch.zeros((), device=device)
        idx = torch.where(hit)[0]
    else:
        tn = torch.full((R,), 2.75, device=device)
        tf = torch.full((R,), 5.35, device=device)
        idx = torch.arange(R, device=device)

    total_bits = torch.zeros((), device=device)
    for s in range(0, len(idx), chunk):
        bi = idx[s:s + chunk]
        bo = o[bi]
        bd = d[bi]
        bd_unit = d_unit[bi]
        btn = tn[bi, None]
        btf = tf[bi, None]
        dt = (btf - btn) / N
        bins = torch.arange(N, device=device, dtype=torch.float32)[None, :]
        if jitter:
            bins = bins + torch.rand((len(bi), N), device=device)
        else:
            bins = bins + 0.5
        t = btn + bins * dt
        pts = bo[:, None, :] + bd[:, None, :] * t[:, :, None]
        du = bd_unit[:, None, :].expand_as(pts)

        if exact:
            sigma, rgb = qmodel.forward_exact_ints(pts, du)
        else:
            sigma, rgb, total_bits = qmodel.forward_quant(pts, du, use_noise=use_noise)
        delta = dt * d_norm[bi]
        s_val = sigma * delta
        alpha = 1.0 - torch.exp(-s_val)
        cum = torch.cumsum(s_val, dim=-1)
        trans = torch.exp(-(cum - s_val))
        w = trans * alpha
        out_rgb[bi] = (w[:, :, None] * rgb).sum(dim=1)
    return out_rgb, total_bits


@torch.no_grad()
def eval_views_q(qmodel, imgs, rays_o, rays_d, idx, device, N=64, use_aabb=True):
    qmodel.eval()
    psnrs = []
    for v in idx:
        o = torch.from_numpy(rays_o[v].reshape(-1, 3)).to(device)
        d = torch.from_numpy(rays_d[v].reshape(-1, 3)).to(device)
        gt = imgs[v]
        pred, _ = render_rays_q(qmodel, o, d, N=N, use_aabb=use_aabb, jitter=False, chunk=8192, exact=True)
        pred = pred.reshape(100, 100, 3).clamp(0, 1).cpu().numpy()
        mse = float(np.mean((pred - gt) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="pe")
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--L_pe", type=int, default=6)
    ap.add_argument("--F_lff", type=int, default=32)
    ap.add_argument("--H_c", type=int, default=16)
    ap.add_argument("--view_mode", default="mlp_direct")
    ap.add_argument("--act", default="silu")
    ap.add_argument("--skip_at", type=int, default=0)
    ap.add_argument("--omega0", type=float, default=15.0)
    ap.add_argument("--omega_h", type=float, default=1.0)
    ap.add_argument("--sigma_act", default="exp")
    ap.add_argument("--N", type=int, default=48)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--target_bits", type=float, default=46800.0)  # ~7120 base-95 bytes!
    ap.add_argument("--lam_init", type=float, default=1e-8)
    ap.add_argument("--init_step_frac", type=float, default=0.10)
    ap.add_argument("--use_all", type=int, default=0)
    ap.add_argument("--load_fp32", default="")
    ap.add_argument("--save", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()

    imgs, rays_o, rays_d, tr_idx, va_idx, poses, focal = load_rays(use_all=bool(args.use_all))
    tr_o = torch.from_numpy(rays_o[tr_idx].reshape(-1, 3))
    tr_d = torch.from_numpy(rays_d[tr_idx].reshape(-1, 3))
    tr_c = torch.from_numpy(imgs[tr_idx].reshape(-1, 3))
    tn, tf, hit = ray_aabb(tr_o, tr_d, torch.tensor(BMIN), torch.tensor(BMAX), t_min_clip=0.5)
    hit_o = tr_o[hit].to(device)
    hit_d = tr_d[hit].to(device)
    hit_c = tr_c[hit].to(device)
    n_rays = hit_o.shape[0]

    base = PureNeRF(
        arch=args.arch, H=args.H, depth=args.depth, L_pe=args.L_pe, F_lff=args.F_lff,
        H_c=args.H_c, view_mode=args.view_mode, act=args.act, skip_at=args.skip_at,
        omega0=args.omega0, omega_h=args.omega_h, sigma_act=args.sigma_act,
    ).to(device)
    if args.load_fp32:
        ckpt = torch.load(args.load_fp32, map_location=device)
        base.load_state_dict(ckpt["state"])
        print(f"Loaded fp32 ckpt {args.load_fp32} (val={ckpt.get('val_psnr', -1):.2f})")

    n_params = base.n_params()
    qmodel = QuantPureNeRF(base, init_step_frac=args.init_step_frac).to(device)

    print(f"RD-QAT Device={device} arch={args.arch} H={args.H} D={args.depth} skip={args.skip_at} "
          f"view={args.view_mode} act={args.act} N={args.N} params={n_params} "
          f"target_bits={args.target_bits:.0f} (~{args.target_bits/math.log2(95):.0f} b95 B) "
          f"use_all={args.use_all}", flush=True)

    # Phase 1: warmup fp32 (if no load_fp32)
    if not args.load_fp32 and args.warmup > 0:
        opt_w = torch.optim.AdamW(base.parameters(), lr=args.lr, weight_decay=0.0)
        sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=args.warmup, eta_min=args.lr * 0.5)
        t0 = time.time()
        for step in range(1, args.warmup + 1):
            base.train()
            ri = torch.randint(0, n_rays, (args.batch,), device=device)
            pred = render_rays(base, hit_o[ri], hit_d[ri], N=args.N, use_aabb=True, jitter=True, chunk=args.batch)
            loss = F.mse_loss(pred, hit_c[ri])
            opt_w.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
            opt_w.step()
            sched_w.step()
            if step % 500 == 0 or step == args.warmup:
                va_m, va_mn, va_mx = eval_views(base, imgs, rays_o, rays_d, va_idx, device, N=args.N, use_aabb=True)
                print(f"  [warmup {step:4d}/{args.warmup}] {time.time()-t0:5.1f}s | val {va_m:.2f} ({va_mn:.2f}..{va_mx:.2f})", flush=True)
        # Re-init step sizes after warmup based on learned weights
        with torch.no_grad():
            for (name, p), ls in zip(base.named_parameters(), qmodel.log_steps):
                std = float(p.detach().std().item())
                ls.fill_(math.log(max(std * args.init_step_frac, 1e-3)))

    # Phase 2: Joint Rate-Distortion QAT with dual-ascent targeting target_bits!
    opt = torch.optim.AdamW([
        {"params": base.parameters(), "lr": args.lr * 0.5},
        {"params": qmodel.log_steps.parameters(), "lr": args.lr * 1.5},
        {"params": qmodel.prior.parameters(), "lr": 1e-2},
    ], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    lam = args.lam_init
    t0 = time.time()
    best_score = -1.0
    for step in range(1, args.steps + 1):
        qmodel.train()
        ri = torch.randint(0, n_rays, (args.batch,), device=device)
        # Use uniform noise first 65%, STE rounding final 35%!
        use_noise = (step < int(args.steps * 0.65))
        pred, total_bits = render_rays_q(
            qmodel, hit_o[ri], hit_d[ri], N=args.N, use_aabb=True, jitter=True,
            chunk=args.batch, use_noise=use_noise, exact=False
        )
        mse = F.mse_loss(pred, hit_c[ri])
        loss = mse + lam * total_bits
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
        opt.step()
        sched.step()

        # Dual ascent on true empirical Shannon entropy every 200 steps
        if step % 200 == 0:
            ints, steps_list = qmodel.get_integer_arrays()
            all_q = np.concatenate([q.ravel() for _, q, _ in ints])
            emp_bits = compute_empirical_entropy_bits(all_q)
            est_bits = float(total_bits.item())
            ratio = emp_bits / args.target_bits
            # Multiplicative dual update with damping
            if ratio > 1.01:
                lam *= min(1.35, 1.0 + 0.8 * (ratio - 1.0))
            elif ratio < 0.99:
                lam *= max(0.70, 1.0 - 0.8 * (1.0 - ratio))
            lam = float(np.clip(lam, 1e-10, 1e-4))

        if step % 1000 == 0 or step == args.steps:
            ints, steps_list = qmodel.get_integer_arrays()
            all_q = np.concatenate([q.ravel() for _, q, _ in ints])
            emp_bits = compute_empirical_entropy_bits(all_q)
            nz_frac = float(np.mean(all_q == 0))
            qmax = int(np.max(np.abs(all_q)))
            va_m, va_mn, va_mx = eval_views_q(qmodel, imgs, rays_o, rays_d, va_idx, device, N=args.N, use_aabb=True)
            print(f"  [RD {step:5d}/{args.steps}] {time.time()-t0:5.1f}s | "
                  f"valQ {va_m:.2f} ({va_mn:.2f}..{va_mx:.2f}) | "
                  f"emp={emp_bits:.0f}b ({emp_bits/math.log2(95):.0f}B, {emp_bits/n_params:.2f}b/w) | "
                  f"z0={nz_frac*100:.1f}% max={qmax} lam={lam:.2e} noise={int(use_noise)}", flush=True)
            if step == args.steps or (emp_bits <= args.target_bits * 1.01 and va_m > best_score):
                if emp_bits <= args.target_bits * 1.01:
                    best_score = va_m
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "state": base.state_dict(),
                    "log_steps": [float(ls.item()) for ls in qmodel.log_steps],
                    "args": vars(args),
                    "n_params": n_params,
                    "val_psnr": va_m,
                    "emp_bits": emp_bits,
                    "qmax": qmax,
                }, args.save)

    # Verify exact rANS encoded byte size!
    ckpt = torch.load(args.save, map_location="cpu")
    all_q_list = []
    param_items = [(n, p) for n, p in base.state_dict().items() if n not in ("bcenter", "bhalf")]
    assert len(param_items) == len(ckpt["log_steps"])
    for (name, p), ls in zip(param_items, ckpt["log_steps"]):
        s = math.exp(max(-10.0, min(2.0, ls)))
        q = torch.round(p.cpu() / s).numpy().astype(np.int32).ravel()
        all_q_list.append(q)
    all_q = np.concatenate(all_q_list)
    f_b, s_b, rad, fi = pack_rans_centered_int(all_q)
    print(f"SAVED {args.save}: valQ={ckpt['val_psnr']:.2f} dB | rANS freq={len(f_b)}B + stream={len(s_b)}B = {len(f_b)+len(s_b)} B (rad={rad})", flush=True)


if __name__ == "__main__":
    main()
