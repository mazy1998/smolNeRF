#!/usr/bin/env python3
"""Round 8 Bounded-Scale Rate-Distortion QAT Trainer (strictly data/train_data.npz).

Supports:
  - --arch untied : NeuS MLP (L=3 or L=4, H arbitrary, view_mode=full)
  - --arch hashed : HashedNet NeuS MLP (L=3 or L=4, H arbitrary, hash_K, cam_gain)
  - --prior {none, spike_slab, gengaus} :
      Active ONLY for step > step_fp, AFTER per-layer set_best_scale_mse() freezes wq.scale!
      Prevents the raw-L1 outlier scale blowup that killed Round 4 rate_lam.
  - EMA reset partway through QAT (at step_ema_start = step_mid) so FP warm-up weights
    do not blur out spike-and-slab zeros.
  - Logs empirical Shannon entropy H(S) and zero fraction %q==mid at every eval step.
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

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "r6_finale"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import codec_r8 as C8  # noqa: E402
import train_r6 as T6  # noqa: E402


def build_model(args: argparse.Namespace) -> T6.R4NeRF:
    return T6.R4NeRF(
        arch=args.arch,
        H=args.H,
        L=args.L,
        w0=args.w0,
        act="siren",
        render_head="neus",
        k_hid=args.k_hid,
        k_io=args.k_io,
        view_mode=args.view_mode,
        hash_K=args.hash_K,
        hash_mode=args.hash_mode,
        cam_gain=args.cam_gain,
    )


def compute_rate_loss_bits(
    model: T6.R4NeRF,
    prior: str,
    pi: float,
    tau: float,
    p_exp: float,
) -> torch.Tensor:
    """Mean negative log2 prior density on normalized u = clamp(w / frozen_scale, -1, 1)."""
    assert prior in ("spike_slab", "gengaus")
    pi = min(max(float(pi), 1e-4), 1.0 - 1e-4)
    tau = max(float(tau), 1e-3)
    inv_ln2 = 1.0 / math.log(2.0)

    total_sum = None
    total_n = 0
    for wq in model.hidden_params():
        s = wq.scale.clamp(min=0.05)
        u = (wq.w / s).clamp(-1.0, 1.0)
        if prior == "spike_slab":
            half = (wq.levels - 1) * 0.5
            sig0 = 0.45 / half
            log_sp = math.log(pi) - math.log(sig0) - 0.5 * (u / sig0) ** 2
            log_sl = math.log(1.0 - pi) - math.log(tau) - 0.5 * (u / tau) ** 2
            nll = -torch.logaddexp(log_sp, log_sl) * inv_ln2
        else:
            # Generalized Gaussian: exp(-(|u|/tau)^b), smoothed as (u^2 + 1e-6)^(b/2)
            # Note: p_exp = b/2 (e.g. 0.5 for Laplace, 0.35 for |u|^0.7)
            nll = (((u * u + 1e-6) / (tau * tau)) ** float(p_exp)) * inv_ln2
        s_val = nll.sum()
        total_sum = s_val if total_sum is None else (total_sum + s_val)
        total_n += int(u.numel())
    assert total_sum is not None and total_n > 0
    return total_sum / float(total_n)


@torch.no_grad()
def hidden_codec_stats(model: T6.R4NeRF) -> tuple[float, float, int]:
    """Return (H_bits, zero_pct, total_est_score_b96) on hard-quantized hidden weights."""
    q_parts = []
    levels = None
    for wq in model.hidden_params():
        levels = wq.levels
        s = float(wq.scale.item()) if bool(wq.fixed_scale.item()) else float(wq.w.abs().max().clamp(min=0.05).item() * 1.001)
        u = (wq.w.detach() / s).clamp(-1.0, 1.0)
        half = (levels - 1) * 0.5
        q = torch.round((u + 1.0) * half).clamp(0.0, float(levels - 1)).long().cpu().numpy().ravel()
        q_parts.append(q)
    syms = np.concatenate(q_parts)
    assert levels is not None
    mid = levels // 2
    zero_pct = 100.0 * float(np.mean(syms == mid))
    h_bits = C8.shannon_entropy(syms, levels)
    est_b = int(round(len(syms) * h_bits / math.log2(96.0)))
    return h_bits, zero_pct, est_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["untied", "hashed"], default="untied")
    ap.add_argument("--H", type=int, default=85)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--w0", type=float, default=20.0)
    ap.add_argument("--k_hid", type=int, default=49)
    ap.add_argument("--k_io", type=int, default=9025)
    ap.add_argument("--view_mode", choices=["none", "full"], default="full")
    ap.add_argument("--hash_K", type=int, default=1036)
    ap.add_argument("--hash_mode", choices=["standard", "balanced"], default="standard")
    ap.add_argument("--cam_gain", action="store_true")

    # RD-QAT knobs
    ap.add_argument("--prior", choices=["none", "spike_slab", "gengaus"], default="none")
    ap.add_argument("--rd_lam", type=float, default=0.0)
    ap.add_argument("--rd_pi", type=float, default=0.35)
    ap.add_argument("--rd_tau", type=float, default=0.30)
    ap.add_argument("--rd_p", type=float, default=0.35, help="Exponent on u^2 (0.5=Laplace, 0.35=|u|^0.7)")

    # Training knobs
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--bg_pen", type=float, default=1e-3)
    ap.add_argument("--fp_frac", type=float, default=0.60)
    ap.add_argument("--qat_mode", choices=["noise", "ste", "mixed"], default="mixed")
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--val_count", type=int, default=12)
    ap.add_argument("--use_all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = T6.get_device()
    data = T6.load_rays(use_all=args.use_all, val_count=args.val_count)

    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    rgb_all = torch.from_numpy(data["rgb"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    fg_mask = data["fg"][hit_idx]
    fg_idx_t = torch.from_numpy(np.where(fg_mask)[0]).to(device)
    bg_flag_all = torch.from_numpy((~fg_mask).astype(np.float32)).to(device)
    n_fg_tot = len(fg_idx_t)
    n_hit = len(hit_idx)

    model = build_model(args).to(device)
    print(
        f"[{Path(args.save).stem}] dev={device} arch={args.arch} H={args.H} L={args.L} "
        f"K={args.hash_K if args.arch == 'hashed' else '-'} k={args.k_hid} cg={int(args.cam_gain)} "
        f"prior={args.prior} lam={args.rd_lam:g} pi={args.rd_pi} tau={args.rd_tau} p={args.rd_p} "
        f"fp={args.fp_frac} steps={args.steps} use_all={args.use_all}",
        flush=True,
    )

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)

    step_fp = int(args.steps * args.fp_frac)
    step_mid = int(args.steps * min(0.95, args.fp_frac + (1.0 - args.fp_frac) * 0.5))
    ramp_len = max(1, int(0.20 * (args.steps - step_fp)))
    # Reset EMA after sparsification starts so FP weights don't blur zeros!
    step_ema_start = step_mid if args.prior != "none" else int(step_fp * 0.5)
    ema_params: dict[str, torch.Tensor] | None = None

    synced = False
    best_q = -1e9
    best_fp = -1e9
    best_state = None
    best_raw_last_state = None
    t0 = time.time()

    for step in range(1, args.steps + 1):
        fg_frac = max(0.0, 0.40 * (1.0 - step / (args.steps * 0.45)))
        n_fg = int(args.batch * fg_frac)
        if n_fg > 0:
            idx = torch.cat([
                fg_idx_t[torch.randint(0, n_fg_tot, (n_fg,), device=device)],
                torch.randint(0, n_hit, (args.batch - n_fg,), device=device),
            ])
        else:
            idx = torch.randint(0, n_hit, (args.batch,), device=device)

        if step <= step_fp:
            qmode = "fp"
        else:
            if not synced:
                for wq in model.hidden_params():
                    s_frozen = wq.set_best_scale_mse()
                synced = True
                print(
                    f"  [step {step}] froze hidden scales: {[round(float(wq.scale.item()), 4) for wq in model.hidden_params()]}",
                    flush=True,
                )
            qmode = ("noise" if step <= step_mid else "ste") if args.qat_mode == "mixed" else args.qat_mode

        rgb_p, acc = T6.render_rays(
            model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx],
            N=args.N, jitter=True, qmode=qmode,
        )
        loss = F.mse_loss(rgb_p, rgb_all[idx])
        if args.bg_pen > 0:
            loss = loss + args.bg_pen * ((acc * bg_flag_all[idx]) ** 2).mean()

        if args.prior != "none" and args.rd_lam > 0.0 and step > step_fp:
            ramp = min(1.0, float(step - step_fp) / float(ramp_len))
            lam_eff = args.rd_lam * ramp
            rate_bits = compute_rate_loss_bits(model, args.prior, args.rd_pi, args.rd_tau, args.rd_p)
            loss = loss + lam_eff * rate_bits

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if args.ema > 0 and step >= step_ema_start:
            if ema_params is None:
                ema_params = {k: v.detach().clone() for k, v in model.named_parameters()}
            else:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        ema_params[k].mul_(args.ema).add_(v.detach(), alpha=1.0 - args.ema)

        if step == 1 or step == step_fp or step == step_mid or step % args.eval_every == 0 or step == args.steps:
            p_fp = T6.eval_val(model, data, device, N=args.N, qmode="fp", ss2x2=False)
            p_q = T6.eval_val(model, data, device, N=args.N, qmode="hard", ss2x2=False)
            hb, zp, eb = hidden_codec_stats(model)
            ema_str = ""
            if ema_params is not None and step > step_ema_start:
                bak = {k: v.detach().clone() for k, v in model.named_parameters()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(ema_params[k])
                p_ema = T6.eval_val(model, data, device, N=args.N, qmode="hard", ss2x2=False)
                hb_e, zp_e, _ = hidden_codec_stats(model)
                ema_str = f" ema={p_ema:.2f}(H={hb_e:.2f},z={zp_e:.0f}%)"
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(bak[k])
            if p_fp > best_fp:
                best_fp = p_fp
            if p_q > best_q and step >= step_fp:
                best_q = p_q
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step == args.steps:
                best_raw_last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            beta_v = math.exp(min(model.log_beta.item(), math.log(90.0)))
            print(
                f"  step {step:5d}/{args.steps} [{qmode:5s}] loss={loss.item():.5f} "
                f"fp={p_fp:.2f} q={p_q:.2f} H={hb:.2f} z={zp:.1f}% ~{eb}B{ema_str} "
                f"beta={beta_v:.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_state = best_raw_last_state if best_raw_last_state is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    final_ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ema_params is not None:
        for k, v in ema_params.items():
            final_ema_state[k] = v.detach().cpu().clone()

    sp = Path(args.save)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": best_state,
        "final_state": final_state,
        "final_ema_state": final_ema_state,
        "args": vars(args).copy(),
        "best_q": best_q,
        "best_fp": best_fp,
    }, sp)
    print(f"SAVED {sp}: best_fp={best_fp:.3f} dB | best_q={best_q:.3f} dB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
