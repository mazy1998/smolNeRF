#!/usr/bin/env python3
"""Round 8b Warm-Start R-D Knee Sweep (strictly data/train_data.npz, 88/12 split).

Warm-starts directly from saved 88/12 baseline `p0_base.pt` (H=85 L=4, 30.892 dB, 24,898 B)
so each Studio R-D probe runs in ~2 min (8,000 steps: 4k noise + 4k ste, lr=2e-3 -> 5e-5).

Modes:
  --mode gengaus  : Frozen-scale Generalized-Gaussian RD-QAT (`lam` ramped over first 1k steps)
  --mode gn_prune : Global Gauss-Newton importance pruning (`H_gn * w^2`), keeping bottom
                    `prune_frac` of all 28,900 hidden weights pinned at exact 0.0 (0 mask bytes!)
                    and fine-tuning unmasked weights + I/O + biases + log_beta.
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
sys.path.insert(0, str(ROOT / "experiments" / "r7_entropy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ec_round_r8 as EC  # noqa: E402
import train_r6 as T6  # noqa: E402
import train_r7 as T7  # noqa: E402
import train_r8 as T8  # noqa: E402


def load_p0_into_r4(ckpt_path: Path, device: torch.device) -> tuple[T6.R4NeRF, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st_r7 = ck["final_ema_state"] if "final_ema_state" in ck else ck["state"]
    a = ck["args"]
    H = int(a["H"])
    L = int(a["L"])
    k_layers = [int(x) for x in a["k_layers"]]
    assert all(k == k_layers[0] for k in k_layers), "Expected uniform k_layers"
    k_hid = k_layers[0]

    model = T6.R4NeRF(
        arch="untied", H=H, L=L, w0=float(a.get("w0", 20.0)),
        act="siren", render_head="neus", k_hid=k_hid,
        k_io=int(a.get("k_io", 9025)), view_mode=a.get("view_mode", "full"),
    ).to(device)
    missing, unexpected = model.load_state_dict(st_r7, strict=False)
    # Only harmless differences allowed (if any)
    assert not missing, f"Missing keys loading p0: {missing}"
    assert not unexpected, f"Unexpected keys loading p0: {unexpected}"
    save_args = {
        "arch": "untied",
        "H": H,
        "L": L,
        "w0": float(a.get("w0", 20.0)),
        "act": "siren",
        "render_head": "neus",
        "k_hid": k_hid,
        "k_io": int(a.get("k_io", 9025)),
        "view_mode": a.get("view_mode", "full"),
        "cam_gain": False,
        "val_count": int(a.get("val_count", 12)),
    }
    return model, save_args


def compute_gn_masks(
    ckpt_path: Path,
    data: dict,
    device: torch.device,
    prune_frac: float,
    gn_batches: int = 240,
    bs: int = 512,
) -> tuple[list[torch.Tensor], float]:
    """Compute global H_gn * w^2 pruning mask using R7NeRF + EC.compute_gn_diag."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["final_ema_state"] if "final_ema_state" in ck else ck["state"]
    a = ck["args"]
    m_r7 = T7.R7NeRF(
        H=int(a["H"]), L=int(a["L"]), k_layers=[int(x) for x in a["k_layers"]],
        k_io=int(a.get("k_io", 9025)), w0=float(a.get("w0", 20.0)),
        view_mode=a.get("view_mode", "full"), split_view=bool(a.get("split_view", False)),
    ).to(device)
    m_r7.load_state_dict(st)
    h_gn, corr = EC.compute_gn_diag(m_r7, data, device, n_batches=gn_batches, bs=bs)
    imps = []
    for li, wq in enumerate(m_r7.Ws):
        w_np = wq.w.detach().cpu().numpy().astype(np.float64)
        imps.append(h_gn[li] * (w_np * w_np))
    flat_imp = np.concatenate([x.ravel() for x in imps])
    thresh = float(np.quantile(flat_imp, prune_frac))
    masks = [
        torch.from_numpy((imp >= thresh).astype(np.float32)).to(device)
        for imp in imps
    ]
    del m_r7
    return masks, corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "experiments" / "r7_entropy" / "probes" / "p0_base.pt"))
    ap.add_argument("--mode", choices=["gengaus", "gn_prune"], required=True)
    ap.add_argument("--rd_lam", type=float, default=1e-3)
    ap.add_argument("--rd_p", type=float, default=0.35)
    ap.add_argument("--rd_tau", type=float, default=0.30)
    ap.add_argument("--prune_frac", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--bg_pen", type=float, default=1e-3)
    ap.add_argument("--ema", type=float, default=0.997)
    ap.add_argument("--val_count", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = T6.get_device()
    data = T6.load_rays(use_all=False, val_count=args.val_count)

    model, save_args = load_p0_into_r4(Path(args.ckpt), device)
    save_args.update({
        "mode": args.mode,
        "rd_lam": args.rd_lam,
        "rd_p": args.rd_p,
        "rd_tau": args.rd_tau,
        "prune_frac": args.prune_frac,
        "steps": args.steps,
        "seed": args.seed,
    })

    p0_fp = T6.eval_val(model, data, device, N=64, qmode="fp", ss2x2=False)
    p0_q = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
    hb0, zp0, eb0 = T8.hidden_codec_stats(model)
    print(
        f"[{Path(args.save).stem}] mode={args.mode} loaded p0: fp={p0_fp:.3f} q={p0_q:.3f} dB "
        f"| H={hb0:.3f} z={zp0:.1f}% ~{eb0}B",
        flush=True,
    )

    masks: list[torch.Tensor] | None = None
    if args.mode == "gn_prune":
        masks, gn_corr = compute_gn_masks(Path(args.ckpt), data, device, args.prune_frac)
        with torch.no_grad():
            kept = 0
            tot = 0
            for wq, m in zip(model.Ws, masks):
                wq.w.mul_(m)
                kept += int(m.sum().item())
                tot += int(m.numel())
        p_pr = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
        hb_p, zp_p, eb_p = T8.hidden_codec_stats(model)
        print(
            f"  GN prune {args.prune_frac*100:.0f}% (corr={gn_corr:.4f}, kept={kept}/{tot}): "
            f"imm_q={p_pr:.3f} dB | H={hb_p:.3f} z={zp_p:.1f}% ~{eb_p}B ({time.time()-t0:.1f}s)",
            flush=True,
        )

    hit_idx = np.where(data["hit"])[0]
    ro_all = torch.from_numpy(data["ro"][hit_idx]).to(device)
    rd_all = torch.from_numpy(data["rd"][hit_idx]).to(device)
    rgb_all = torch.from_numpy(data["rgb"][hit_idx]).to(device)
    tn_all = torch.from_numpy(data["tn"][hit_idx]).to(device)
    tf_all = torch.from_numpy(data["tf"][hit_idx]).to(device)
    bg_flag_all = torch.from_numpy((~data["fg"][hit_idx]).astype(np.float32)).to(device)
    n_hit = len(hit_idx)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-5)

    step_mid = args.steps // 2
    ramp_len = min(1000, max(1, args.steps // 4))
    ema_params: dict[str, torch.Tensor] | None = None
    best_q = -1e9
    best_state = None

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_hit, (args.batch,), device=device)
        qmode = "noise" if step <= step_mid else "ste"

        rgb_p, acc = T6.render_rays(
            model, ro_all[idx], rd_all[idx], tn_all[idx], tf_all[idx],
            N=64, jitter=True, qmode=qmode,
        )
        loss = F.mse_loss(rgb_p, rgb_all[idx])
        if args.bg_pen > 0:
            loss = loss + args.bg_pen * ((acc * bg_flag_all[idx]) ** 2).mean()

        if args.mode == "gengaus" and args.rd_lam > 0:
            ramp = min(1.0, float(step) / float(ramp_len))
            rate_bits = T8.compute_rate_loss_bits(model, "gengaus", 0.35, args.rd_tau, args.rd_p)
            loss = loss + (args.rd_lam * ramp) * rate_bits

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

        if args.ema > 0 and step >= step_mid:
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

        if step == step_mid or step % args.eval_every == 0 or step == args.steps:
            p_q = T6.eval_val(model, data, device, N=64, qmode="hard", ss2x2=False)
            hb, zp, eb = T8.hidden_codec_stats(model)
            ema_str = ""
            if ema_params is not None and step > step_mid:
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
            if p_q > best_q:
                best_q = p_q
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  step {step:5d}/{args.steps} [{qmode:5s}] loss={loss.item():.5f} "
                f"q={p_q:.3f} H={hb:.3f} z={zp:.1f}% ~{eb}B{ema_str} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ema_params is not None:
        for k, v in ema_params.items():
            final_ema_state[k] = v.detach().cpu().clone()

    sp = Path(args.save)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": best_state if best_state is not None else final_state,
        "final_state": final_state,
        "final_ema_state": final_ema_state,
        "args": save_args,
        "best_q": best_q,
        "best_fp": p0_fp,
    }, sp)
    print(f"SAVED {sp}: best_q={best_q:.3f} dB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
