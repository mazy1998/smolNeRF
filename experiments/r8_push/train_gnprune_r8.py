#!/usr/bin/env python3
"""Round 8c: End-to-End 2-Stage Progressive GN-Prune + Mixed QAT Trainer.

Strictly reads data/train_data.npz. Works for any untied NeuS MLP (L=3, 4, H arbitrary).

Schedule:
  1. FP warm-up      : step 1 .. step_fp (fp_frac, default 0.60)
  2. Scale freeze    : step_fp + 1 -> wq.set_best_scale_mse() on every Ws[l]
  3. Stage-1 prune   : step_fp + 1 -> H_gn * w^2 global prune to 0.5 * prune_frac
  4. Stage-2 prune   : step_p2     -> recompute H_gn, expand global prune to prune_frac
  5. Noise -> STE QAT: noise from step_fp+1 to step_ste, then ste to steps
  6. Masked EMA      : reset at step_ste, keep masked zeros strictly exact 0.0!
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

import train_r6 as T6  # noqa: E402
import train_r8 as T8  # noqa: E402


def compute_gn_diag_r4(
    model: T6.R4NeRF,
    data: dict,
    device: torch.device,
    n_batches: int = 240,
    bs: int = 512,
    seed: int = 42,
) -> tuple[list[np.ndarray], float]:
    """Random-probe Gauss-Newton diagonal H_gn for model.Ws strictly on training rays."""
    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    n_hit = len(hit_idx)

    h1 = [np.zeros(wq.w.shape, dtype=np.float64) for wq in model.Ws]
    h2 = [np.zeros(wq.w.shape, dtype=np.float64) for wq in model.Ws]

    was_training = model.training
    model.eval()
    req_bak = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for wq in model.Ws:
        wq.w.requires_grad_(True)

    rng = np.random.default_rng(seed)
    z_gen = torch.Generator(device=device).manual_seed(seed + 57)

    for bi in range(n_batches):
        idx = torch.tensor(rng.integers(0, n_hit, size=bs), dtype=torch.long, device=device)
        for wq in model.Ws:
            if wq.w.grad is not None:
                wq.w.grad.zero_()
        rgb_p, _ = T6.render_rays(
            model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx],
            N=64, jitter=False, qmode="fp",
        )
        z = torch.randn(rgb_p.shape, generator=z_gen, device=device, dtype=rgb_p.dtype)
        ((rgb_p * z).sum() / float(bs * 3)).backward()
        target = h1 if bi < (n_batches // 2) else h2
        for li, wq in enumerate(model.Ws):
            g = wq.w.grad.detach().cpu().numpy().astype(np.float64)
            target[li] += (g * g) * float(bs * 3)

    for p, req in zip(model.parameters(), req_bak):
        p.requires_grad_(req)
    if was_training:
        model.train()

    h1 = [a / (n_batches // 2) for a in h1]
    h2 = [a / (n_batches - n_batches // 2) for a in h2]
    h_all = [0.5 * (a + b) for a, b in zip(h1, h2)]

    v1 = np.concatenate([a.ravel() for a in h1])
    v2 = np.concatenate([a.ravel() for a in h2])
    corr = float(np.corrcoef(np.log(v1 + 1e-30), np.log(v2 + 1e-30))[0, 1])
    return h_all, corr


def build_gn_mask(
    model: T6.R4NeRF,
    h_gn: list[np.ndarray],
    prune_frac: float,
    device: torch.device,
    prev_masks: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], int, int]:
    """Global H_gn * w^2 importance mask; already-masked zeros stay at 0.0."""
    imps = []
    for li, wq in enumerate(model.Ws):
        w_np = wq.w.detach().cpu().numpy().astype(np.float64)
        imp = h_gn[li] * (w_np * w_np)
        if prev_masks is not None:
            pm = prev_masks[li].detach().cpu().numpy()
            imp = np.where(pm > 0.5, imp, -1.0)
        imps.append(imp)
    flat = np.concatenate([x.ravel() for x in imps])
    thresh = float(np.quantile(flat, prune_frac))
    # Ensure strict exact count if ties exist at -1.0
    n_tot = len(flat)
    target_zero = int(round(prune_frac * n_tot))
    order = np.argsort(flat, kind="mergesort")
    keep_flat = np.ones(n_tot, dtype=np.float32)
    keep_flat[order[:target_zero]] = 0.0

    masks = []
    off = 0
    for wq in model.Ws:
        sz = wq.w.numel()
        m = keep_flat[off:off + sz].reshape(wq.w.shape)
        masks.append(torch.from_numpy(m).to(device))
        off += sz
    n_kept = int(keep_flat.sum())
    return masks, n_kept, n_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=90)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--w0", type=float, default=20.0)
    ap.add_argument("--k_hid", type=int, default=49)
    ap.add_argument("--k_io", type=int, default=9025)
    ap.add_argument("--prune_frac", type=float, default=0.28)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--bg_pen", type=float, default=1e-3)
    ap.add_argument("--fp_frac", type=float, default=0.60)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--gn_batches", type=int, default=240)
    ap.add_argument("--val_count", type=int, default=12)
    ap.add_argument("--use_all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

    t0 = time.time()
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

    model = T6.R4NeRF(
        arch="untied", H=args.H, L=args.L, w0=args.w0,
        act="siren", render_head="neus", k_hid=args.k_hid,
        k_io=args.k_io, view_mode="full",
    ).to(device)

    step_fp = int(args.steps * args.fp_frac)
    step_p2 = int(args.steps * (args.fp_frac + 0.12 * (1.0 - args.fp_frac)))
    step_ste = int(args.steps * (args.fp_frac + 0.60 * (1.0 - args.fp_frac)))
    print(
        f"[{Path(args.save).stem}] dev={device} H={args.H} L={args.L} pf={args.prune_frac:.2f} "
        f"steps={args.steps} (fp={step_fp} p2={step_p2} ste={step_ste}) use_all={args.use_all}",
        flush=True,
    )

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)

    synced = False
    p2_done = (args.prune_frac <= 0.0)
    masks: list[torch.Tensor] | None = None
    ema_params: dict[str, torch.Tensor] | None = None
    best_q = -1e9
    best_fp = -1e9
    best_state = None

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
                for wq in model.Ws:
                    wq.set_best_scale_mse()
                synced = True
                sc_list = [round(float(wq.scale.item()), 4) for wq in model.Ws]
                print(f"  [step {step}] froze scales: {sc_list}", flush=True)
                if args.prune_frac > 0.0:
                    f1 = 0.5 * args.prune_frac
                    h_gn, corr = compute_gn_diag_r4(model, data, device, n_batches=args.gn_batches, seed=42)
                    masks, kept, tot = build_gn_mask(model, h_gn, f1, device, prev_masks=None)
                    with torch.no_grad():
                        for wq, m in zip(model.Ws, masks):
                            wq.w.mul_(m)
                    print(f"  [step {step}] Stage-1 GN-prune {f1*100:.1f}% (corr={corr:.4f}, kept={kept}/{tot})", flush=True)

            if not p2_done and step >= step_p2:
                h_gn, corr = compute_gn_diag_r4(model, data, device, n_batches=args.gn_batches, seed=137)
                masks, kept, tot = build_gn_mask(model, h_gn, args.prune_frac, device, prev_masks=masks)
                with torch.no_grad():
                    for wq, m in zip(model.Ws, masks):
                        wq.w.mul_(m)
                p2_done = True
                print(f"  [step {step}] Stage-2 GN-prune {args.prune_frac*100:.1f}% (corr={corr:.4f}, kept={kept}/{tot})", flush=True)

            qmode = "noise" if step < step_ste else "ste"

        rgb_p, acc = T6.render_rays(
            model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx],
            N=64, jitter=True, qmode=qmode,
        )
        loss = F.mse_loss(rgb_p, rgb_all[idx])
        if args.bg_pen > 0:
            loss = loss + args.bg_pen * ((acc * bg_flag_all[idx]) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if masks is not None:
            for wq, m in zip(model.Ws, masks):
                if wq.w.grad is not None:
                    wq.w.grad.mul_(m)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if masks is not None:
            with torch.no_grad():
                for wq, m in zip(model.Ws, masks):
                    wq.w.mul_(m)
        sched.step()

        if args.ema > 0 and step >= step_ste:
            if ema_params is None:
                ema_params = {k: v.detach().clone() for k, v in model.named_parameters()}
            else:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        ema_params[k].mul_(args.ema).add_(v.detach(), alpha=1.0 - args.ema)
                if masks is not None:
                    with torch.no_grad():
                        for li, m in enumerate(masks):
                            ema_params[f"Ws.{li}.w"].mul_(m)

        if step == 1 or step == step_fp or step == step_p2 or step == step_ste or step % args.eval_every == 0 or step == args.steps:
            p_fp = T6.eval_val(model, data, device, N=64, qmode="fp", ss2x2=False)
            p_q = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
            hb, zp, eb = T8.hidden_codec_stats(model)
            ema_str = ""
            if ema_params is not None and step > step_ste:
                bak = {k: v.detach().clone() for k, v in model.named_parameters()}
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(ema_params[k])
                p_ema = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
                hb_e, zp_e, eb_e = T8.hidden_codec_stats(model)
                ema_str = f" ema={p_ema:.3f}(H={hb_e:.2f},z={zp_e:.1f}%,~{eb_e}B)"
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        v.copy_(bak[k])
            if p_fp > best_fp:
                best_fp = p_fp
            if p_q > best_q and step >= step_p2:
                best_q = p_q
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            beta_v = math.exp(min(model.log_beta.item(), math.log(90.0)))
            print(
                f"  step {step:5d}/{args.steps} [{qmode:5s}] loss={loss.item():.5f} "
                f"fp={p_fp:.2f} q={p_q:.3f} H={hb:.3f} z={zp:.1f}% ~{eb}B{ema_str} "
                f"beta={beta_v:.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ema_params is not None:
        for k, v in ema_params.items():
            final_ema_state[k] = v.detach().cpu().clone()

    save_args = {
        "arch": "untied",
        "H": args.H,
        "L": args.L,
        "w0": args.w0,
        "act": "siren",
        "render_head": "neus",
        "k_hid": args.k_hid,
        "k_io": args.k_io,
        "view_mode": "full",
        "cam_gain": False,
        "prune_frac": args.prune_frac,
        "steps": args.steps,
        "fp_frac": args.fp_frac,
        "use_all": args.use_all,
        "val_count": args.val_count,
        "seed": args.seed,
    }
    sp = Path(args.save)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": best_state if best_state is not None else final_state,
        "final_state": final_state,
        "final_ema_state": final_ema_state,
        "args": save_args,
        "best_q": best_q,
        "best_fp": best_fp,
    }, sp)
    print(f"SAVED {sp}: best_fp={best_fp:.3f} dB | best_q={best_q:.3f} dB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
