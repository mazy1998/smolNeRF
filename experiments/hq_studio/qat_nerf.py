#!/usr/bin/env python3
"""Entropy-Constrained Quantization-Aware Training (ECQAT) for sub-30KB / ~15KB Studio NeRF.

Starts from a converged fp32 checkpoint, attaches learnable per-layer step sizes delta_l
and Laplace scale b_l, minimizes MSE + lam * estimated_bits (exact continuous entropy bound
via Laplace CDF over quantization bins), and saves best PSNR-at-target-bytes checkpoint!
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rans_codec as rc
from export_sub import build_submission_code, collect_tensors, load_model_from_ckpt
from train_nerf import (
    StudioMLP,
    build_ray_dataset,
    eval_views,
    get_device,
    load_train_npz,
    render_rays,
)

ROOT = Path("/Users/mazeyarmoeini/Desktop/dev/smolNeRF")


def get_param_list(model):
    """Ordered list of (name, nn.Parameter, is_weight) matching collect_tensors()."""
    out = []
    def add_lin(name, lin):
        out.append((f"{name}.w", lin.weight, True))
        out.append((f"{name}.b", lin.bias, False))
    add_lin("in", model.fc_in)
    if model.tied_layers:
        add_lin("sh", model.fc_shared)
    else:
        for i, fc in enumerate(model.fcs):
            add_lin(f"h{i}", fc)
    if model.view_mode in ("none", "sh"):
        add_lin("out", model.fc_out)
    else:
        add_lin("sig", model.fc_sigma)
        add_lin("feat", model.fc_feat)
        add_lin("d1", model.fc_dir1)
        add_lin("rgb", model.fc_rgb)
    return out


def laplace_cdf(x, b):
    """CDF of zero-mean Laplace(0, b)."""
    return torch.where(x < 0, 0.5 * torch.exp(x / b), 1.0 - 0.5 * torch.exp(-x / b))


def estimate_entropy_and_quant(params_info, log_deltas, log_bs, K, soft_noise=False):
    """Apply STE quantization to a functional dict and return (loss_bits, total_syms_est).

    For speed & simplicity we quantize weights/biases in-place via a context manager
    outside? No, to preserve exact gradients w.r.t. params AND log_deltas, we use
    parameterized forward via torch.nn.utils.stateless or manual override.
    """
    pass


def ste_round(x):
    return x + (torch.round(x) - x).detach()


def fake_quant_param(w, delta, qmax, use_noise=False):
    u = w / delta
    if use_noise:
        # Uniform noise U(-0.5, 0.5) for smooth entropy optimization
        uq = (u + (torch.rand_like(u) - 0.5)).clamp(-qmax - 0.5, qmax + 0.5)
    else:
        uq = ste_round(u.clamp(-qmax, qmax))
    return uq * delta


def bin_bits_laplace(u, b, qmax):
    """Differentiable bit-rate estimate -log2 P(round(u)) under Laplace(0, b), overflow/cancellation-free."""
    uc = u.clamp(-qmax, qmax).abs()
    # At uc == 0 (bin [-0.5, 0.5]): p = 1 - exp(-0.5/b)
    # In general for exact symmetric bin [u-0.5, u+0.5]:
    #   if |u| < 0.5: 1 - 0.5*(exp(-(0.5-u)/b) + exp(-(0.5+u)/b))
    #   if |u| >= 0.5: 0.5 * exp(-(|u|-0.5)/b) * (1 - exp(-1/b))
    inv_b = 1.0 / b
    p_mid = 1.0 - 0.5 * (torch.exp(-((0.5 - uc) * inv_b).clamp(0.0, 40.0)) + torch.exp(-((0.5 + uc) * inv_b).clamp(0.0, 40.0)))
    p_tail = 0.5 * torch.exp(-((uc - 0.5) * inv_b).clamp(0.0, 40.0)) * (1.0 - torch.exp(-inv_b.clamp(0.0, 40.0)))
    p = torch.where(uc < 0.5, p_mid, p_tail)
    return -torch.log2(p.clamp(min=1e-6))


def actual_rans_bytes(model, deltas_dict, K, eval_Nc, eval_Nf):
    items = collect_tensors(model)
    qmax = K // 2
    syms_list = []
    scales = []
    for name, arr, is_w in items:
        s = float(deltas_dict[name])
        q = np.clip(np.round(arr / s), -qmax, qmax).astype(np.int64)
        syms_list.append((q + qmax).reshape(-1))
        scales.append(s)
    all_syms = np.concatenate(syms_list)
    freqs = rc.build_freq_table(all_syms, K, total=rc.M)
    blob, _ = rc.rans_encode(all_syms, freqs)
    p = freqs[freqs > 0] / rc.M
    H = -float(np.sum(p * np.log2(p)))
    return len(blob), H, all_syms, scales, freqs, items


class QuantizedStudioWrapper(nn.Module):
    """Wraps StudioMLP and runs exact forward with STE-quantized weights & biases."""
    def __init__(self, base: StudioMLP, K: int, init_clip=3.5):
        super().__init__()
        self.base = base
        self.K = K
        self.qmax = K // 2
        self.pinfo = get_param_list(base)
        # Learnable log_delta and log_b per tensor
        init_ld = []
        init_lb = []
        for name, p, is_w in self.pinfo:
            with torch.no_grad():
                arr = p.detach()
                mx = float(arr.abs().max()) + 1e-8
                if is_w:
                    std = float(arr.std()) + 1e-8
                    cap = min(mx, init_clip * std)
                else:
                    cap = mx
                d0 = max(cap / self.qmax, 1e-5)
                b0 = max(float(arr.abs().mean()) / d0, 0.4)
            init_ld.append(math.log(d0))
            init_lb.append(math.log(b0))
        self.log_deltas = nn.Parameter(torch.tensor(init_ld, dtype=torch.float32))
        self.log_bs = nn.Parameter(torch.tensor(init_lb, dtype=torch.float32))

    def deltas_dict(self):
        with torch.no_grad():
            ds = torch.exp(self.log_deltas).cpu().numpy()
        return {name: float(ds[i]) for i, (name, _, _) in enumerate(self.pinfo)}

    def linear_q(self, x, lin, idx_w, idx_b, use_noise=False):
        dw = torch.exp(self.log_deltas[idx_w]).clamp(min=1e-5)
        db = torch.exp(self.log_deltas[idx_b]).clamp(min=1e-5)
        wq = fake_quant_param(lin.weight, dw, self.qmax, use_noise=use_noise)
        bq = fake_quant_param(lin.bias, db, self.qmax, use_noise=use_noise)
        return F.linear(x, wq, bq)

    def entropy_loss(self, use_noise=False):
        tot_bits = 0.0
        tot_n = 0
        for i, (name, p, is_w) in enumerate(self.pinfo):
            d = torch.exp(self.log_deltas[i]).clamp(min=1e-5)
            b = torch.exp(self.log_bs[i]).clamp(min=0.15, max=20.0)
            u = p / d
            if use_noise:
                u = u + (torch.rand_like(u) - 0.5)
            tot_bits = tot_bits + bin_bits_laplace(u, b, self.qmax).sum()
            tot_n += p.numel()
        return tot_bits / tot_n, tot_n

    def forward_pts(self, x, d=None, use_noise=False):
        m = self.base
        pe = m._encode_x(x)
        h = m._act(self.linear_q(pe, m.fc_in, 0, 1, use_noise))
        pi = 2
        if m.tied_layers:
            for _ in range(m.n_layers - 1):
                z = m._act(self.linear_q(h, m.fc_shared, 2, 3, use_noise))
                h = h + z if m.skip_mode == "res" else z
            pi = 4
        else:
            for li, fc in enumerate(m.fcs):
                if li == m.concat_idx - 1:
                    h = m._act(self.linear_q(torch.cat([h, pe], -1), fc, pi, pi + 1, use_noise))
                else:
                    z = m._act(self.linear_q(h, fc, pi, pi + 1, use_noise))
                    h = h + z if m.skip_mode == "res" else z
                pi += 2

        if m.view_mode == "none":
            out = self.linear_q(h, m.fc_out, pi, pi + 1, use_noise)
            rs = out[..., 0]
            rgb = torch.sigmoid(out[..., 1:])
        elif m.view_mode == "sh":
            out = self.linear_q(h, m.fc_out, pi, pi + 1, use_noise)
            rs = out[..., 0]
            coeffs = out[..., 1:].view(*out.shape[:-1], 3, m.n_sh)
            from train_nerf import sh_basis_torch
            b = sh_basis_torch(d, m.sh_deg)
            rgb = torch.sigmoid((coeffs * b.unsqueeze(-2)).sum(-1))
        else:
            rs = self.linear_q(h, m.fc_sigma, pi, pi + 1, use_noise).squeeze(-1)
            ft = self.linear_q(h, m.fc_feat, pi + 2, pi + 3, use_noise)
            from train_nerf import pos_enc_torch
            de = pos_enc_torch(d, m.L_dir, scale=math.pi)
            hd = m._act(self.linear_q(torch.cat([ft, de], -1), m.fc_dir1, pi + 4, pi + 5, use_noise))
            rgb = torch.sigmoid(self.linear_q(hd, m.fc_rgb, pi + 6, pi + 7, use_noise))

        if m.sigma_act == "softplus":
            sig = F.softplus(rs)
        elif m.sigma_act == "relu":
            sig = F.relu(rs)
        else:
            sig = torch.exp(rs.clamp(-10.0, 5.0))
        return sig, rgb


def render_rays_q(wrap, ro, rd, tn, tf, N_c=32, N_f=0, jitter=True, use_noise=False):
    from train_nerf import sample_pdf, vol_render
    R = ro.shape[0]
    dev = ro.device
    rn = torch.norm(rd, dim=-1, keepdim=True)
    ru = rd / rn
    if jitter:
        u = torch.rand(R, N_c, device=dev, dtype=ro.dtype)
        edges = torch.linspace(0.0, 1.0, N_c + 1, device=dev, dtype=ro.dtype)
        tf_ = edges[:-1].unsqueeze(0) + u * (1.0 / N_c)
    else:
        tf_ = ((torch.arange(N_c, device=dev, dtype=ro.dtype) + 0.5) / N_c).unsqueeze(0).expand(R, N_c)
    z_c = tn.unsqueeze(-1) + tf_ * (tf - tn).unsqueeze(-1)
    pc = ro.unsqueeze(1) + rd.unsqueeze(1) * z_c.unsqueeze(-1)
    dc = ru.unsqueeze(1).expand(-1, N_c, -1) if wrap.base.view_mode != "none" else None
    sc, cc = wrap.forward_pts(pc.reshape(-1, 3), dc.reshape(-1, 3) if dc is not None else None, use_noise=use_noise)
    sc = sc.view(R, N_c)
    cc = cc.view(R, N_c, 3)
    dz_c = torch.cat([z_c[..., 1:] - z_c[..., :-1], (tf - z_c[..., -1]).unsqueeze(-1)], dim=-1)
    comp_c, w_c = vol_render(sc, cc, dz_c * rn)
    if N_f <= 0:
        return comp_c, comp_c
    z_mid = 0.5 * (z_c[..., 1:] + z_c[..., :-1])
    bins = torch.cat([tn.unsqueeze(-1), z_mid, tf.unsqueeze(-1)], dim=-1)
    with torch.no_grad():
        z_f = sample_pdf(bins, w_c.detach(), N_f, det=not jitter)
    z_all, _ = torch.sort(torch.cat([z_c, z_f], dim=-1), dim=-1)
    na = N_c + N_f
    pf = ro.unsqueeze(1) + rd.unsqueeze(1) * z_all.unsqueeze(-1)
    df = ru.unsqueeze(1).expand(-1, na, -1) if wrap.base.view_mode != "none" else None
    sf, cf = wrap.forward_pts(pf.reshape(-1, 3), df.reshape(-1, 3) if df is not None else None, use_noise=use_noise)
    sf = sf.view(R, na)
    cf = cf.view(R, na, 3)
    dz_f = torch.cat([z_all[..., 1:] - z_all[..., :-1], (tf - z_all[..., -1]).unsqueeze(-1)], dim=-1)
    comp_f, _ = vol_render(sf, cf, dz_f * rn)
    return comp_f, comp_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=31)
    ap.add_argument("--lam", type=float, default=1e-4, help="MSE + lam * bits_per_param")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_d", type=float, default=3e-3)
    ap.add_argument("--init_clip", type=float, default=3.5)
    ap.add_argument("--N_c", type=int, default=32)
    ap.add_argument("--N_f", type=int, default=0)
    ap.add_argument("--eval_Nc", type=int, default=48)
    ap.add_argument("--eval_Nf", type=int, default=0)
    ap.add_argument("--val_views", type=int, default=10)
    ap.add_argument("--val_split", default="even")
    ap.add_argument("--full_train", action="store_true")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--noise_frac", type=float, default=0.0, help="Fraction of initial steps using uniform noise vs STE")
    args = ap.parse_args()

    dev = get_device(args.device)
    base, ck = load_model_from_ckpt(args.ckpt)
    images, poses, focal = load_train_npz()

    if args.full_train:
        tr_idx = list(range(100))
        val_idx = list(range(90, 100))
    else:
        if args.val_split == "last":
            val_idx = list(range(100 - args.val_views, 100))
        else:
            step = 100 // args.val_views
            val_idx = list(range(step // 2, 100, step))[:args.val_views]
        tr_idx = [i for i in range(100) if i not in set(val_idx)]

    ro_tr, rd_tr, tn_tr, tf_tr, rgb_tr = build_ray_dataset(images, poses, focal, tr_idx)
    ro_t = torch.from_numpy(ro_tr).to(dev)
    rd_t = torch.from_numpy(rd_tr).to(dev)
    tn_t = torch.from_numpy(tn_tr).to(dev)
    tf_t = torch.from_numpy(tf_tr).to(dev)
    rgb_t = torch.from_numpy(rgb_tr).to(dev)
    n_rays = len(ro_t)

    wrap = QuantizedStudioWrapper(base, K=args.K, init_clip=args.init_clip).to(dev)
    opt = torch.optim.Adam([
        {"params": base.parameters(), "lr": args.lr},
        {"params": [wrap.log_deltas, wrap.log_bs], "lr": args.lr_d},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    t0 = time.time()
    n_noise = int(args.steps * args.noise_frac)
    for step in range(1, args.steps + 1):
        use_noise = step <= n_noise
        idx = torch.randint(0, n_rays, (args.batch,), device=dev)
        pf, pc = render_rays_q(wrap, ro_t[idx], rd_t[idx], tn_t[idx], tf_t[idx],
                               N_c=args.N_c, N_f=args.N_f, jitter=True, use_noise=use_noise)
        mse = F.mse_loss(pf, rgb_t[idx])
        if args.N_f > 0:
            mse = mse + 0.5 * F.mse_loss(pc, rgb_t[idx])
        bpp, n_tot = wrap.entropy_loss(use_noise=use_noise)
        loss = mse + args.lam * bpp

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrap.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps:
            el = time.time() - t0
            psnr_tr = -10.0 * math.log10(max(float(mse.detach().cpu()), 1e-12))
            ds = wrap.deltas_dict()
            nb, H, _, _, _, _ = actual_rans_bytes(base, ds, args.K, args.eval_Nc, args.eval_Nf)
            # Evaluate quantized model on val views
            backup = {k: v.clone() for k, v in base.state_dict().items()}
            with torch.no_grad():
                for name, p, _ in wrap.pinfo:
                    s = ds[name]
                    q = torch.clamp(torch.round(p / s), -wrap.qmax, wrap.qmax)
                    p.copy_(q * s)
            vm, vmin, vmax, _ = eval_views(base, images, poses, focal, val_idx, dev,
                                           N_c=args.eval_Nc, N_f=args.eval_Nf)
            base.load_state_dict(backup)
            print(f"[{step:5d}/{args.steps}] {el:5.1f}s | bpp_est={float(bpp):.3f} | H={H:.3f} | payload={nb:,} B | "
                  f"tr={psnr_tr:5.2f} | {'san' if args.full_train else 'val'}={vm:5.2f} dB (min {vmin:5.2f})",
                  flush=True)

    # Export final quantized submission
    ds = wrap.deltas_dict()
    nb, H, all_syms, scales, freqs, items = actual_rans_bytes(base, ds, args.K, args.eval_Nc, args.eval_Nf)
    src = build_submission_code(base, items, all_syms, scales, freqs, args.K,
                                eval_Nc=args.eval_Nc, eval_Nf=args.eval_Nf, codec="rans")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(src.encode("ascii"))
    print(f"EXPORTED {out_path} | total={len(src.encode('ascii')):,} B (payload={nb:,} B, H={H:.3f} b/sym)")


if __name__ == "__main__":
    main()
