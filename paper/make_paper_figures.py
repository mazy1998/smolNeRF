#!/usr/bin/env python3
"""Generate crisp 300-DPI white-background publication figures for the smolNeRF paper."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import eval as E  # noqa: E402

OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TINY_NERF_B = 1927184
FULL_NERF_B = 4766752
RAW_IMG_B = 30000
QR_MAX_B = 2953

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#0f172a",
    "text.color": "#0f172a",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#e2e8f0",
    "font.family": "DejaVu Sans",
    "savefig.dpi": 300,
})


def classify(name: str) -> str:
    if name.startswith("r6_"):
        return "R6 Finale (zero-sym)"
    if name.startswith("r4_") or name.startswith("r5_"):
        return "R4–R5 NeuS / rANS (zero-sym)"
    if name.startswith("r3_nosym_"):
        return "R3 Zero-Sym baseline"
    if name.startswith("hq_"):
        return "R2 HQ (soft-sym / u84)"
    return "R1–R2 Early (hard-sym)"


def make_pareto(imgs, poses, focal, raw_b, mean_png):
    results = []
    for f in sorted((ROOT / "submissions").glob("*.py")):
        if f.name.startswith("_"):
            continue
        try:
            r = E.evaluate_submission(f, imgs, poses, focal, do_render=False)
            results.append(r)
        except Exception:
            pass
    pareto = E.compute_pareto(results)
    pareto_names = {r["name"] for r in pareto}

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    palette = {
        "R1–R2 Early (hard-sym)": ("#94a3b8", "o", 24, 0.45),
        "R2 HQ (soft-sym / u84)": ("#0284c7", "o", 30, 0.55),
        "R3 Zero-Sym baseline": ("#059669", "D", 46, 0.92),
        "R4–R5 NeuS / rANS (zero-sym)": ("#ea580c", "P", 54, 0.92),
        "R6 Finale (zero-sym)": ("#dc2626", "*", 155, 1.0),
    }
    for grp, (col, mk, sz, alp) in palette.items():
        pts = [r for r in results if classify(r["name"]) == grp]
        if not pts:
            continue
        xs = [r["bytes"] for r in pts]
        ys = [r["psnr_mean"] for r in pts]
        ax.scatter(
            xs, ys, s=sz, c=col, marker=mk, alpha=alp,
            edgecolors="#0f172a" if grp.startswith("R6") else "none",
            linewidths=0.6, label=grp, zorder=7 if grp.startswith("R6") else 4,
        )

    # Zero-sym championship frontier line
    champions = ["r3_nosym_20db", "r5_s1k_neus", "r6_hash_2500b", "r6_subpng", "r6_studio"]
    by_name = {r["name"]: r for r in results}
    cx = [by_name[n]["bytes"] for n in champions if n in by_name]
    cy = [by_name[n]["psnr_mean"] for n in champions if n in by_name]
    ax.plot(cx, cy, color="#dc2626", lw=1.6, alpha=0.85, zorder=5, label="Zero-sym championship ladder")

    # Overall Pareto step
    px = [r["bytes"] for r in pareto]
    py = [r["psnr_mean"] for r in pareto]
    ax.step(px, py, where="post", color="#475569", lw=1.0, ls="--", alpha=0.6, zorder=2, label="Overall Pareto")

    # Reference vertical lines
    refs = [
        (QR_MAX_B, "#7c3aed", ":", "1 QR v40-L\n2,953 B", 18.0, "left", 1.12),
        (mean_png, "#db2777", ":", f"1 test PNG\n{int(round(mean_png)):,} B", 18.0, "left", 1.12),
        (RAW_IMG_B, "#dc2626", ":", "1 raw img\n30,000 B", 18.0, "left", 1.12),
        (TINY_NERF_B, "#ca8a04", "-.", "tiny_nerf\n1.93 MB", 29.8, "right", 0.88),
        (FULL_NERF_B, "#4338ca", "-.", "Full NeRF\n4.77 MB", 25.0, "right", 0.88),
    ]
    for xv, col, ls, txt, yt, ha, mult in refs:
        ax.axvline(xv, color=col, ls=ls, lw=1.15, alpha=0.8)
        ax.text(xv * mult, yt, txt, color=col, fontsize=7.0, ha=ha, va="bottom" if yt < 22 else "top", fontweight="bold")

    annots = {
        "r3_nosym_20db": ("619 B\n20.85 dB", (10, -24), "#059669", "left"),
        "r5_s1k_neus": ("997 B\n22.40 dB", (12, -16), "#ea580c", "left"),
        "r6_hash_2500b": ("2,525 B\n24.28 dB", (-6, 15), "#dc2626", "center"),
        "r6_subpng": ("7,875 B\n28.66 dB", (-10, 14), "#dc2626", "right"),
        "r6_studio": ("24,505 B\n31.59 dB", (14, 2), "#dc2626", "left"),
    }
    for name, (txt, (dx, dy), col, ha) in annots.items():
        if name in by_name:
            r = by_name[name]
            ax.annotate(
                txt, (r["bytes"], r["psnr_mean"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=7.2, fontweight="bold", color=col, ha=ha,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.7),
                zorder=8,
            )

    ax.set_xscale("log")
    ax.set_xlim(380, 7.5e6)
    ax.set_ylim(17.6, 33.2)
    ticks = [400, 1000, 3000, 8000, 30000, 100000, 500000, 2000000, 5000000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["400 B", "1 KB", "3 KB", "8 KB", "30 KB", "100 KB", "500 KB", "2 MB", "5 MB"], fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(True, which="major", lw=0.6)
    ax.set_xlabel("Total Self-Contained Python File Size (bytes, log scale; code + decoder + raymarcher + weights)", fontsize=8.8)
    ax.set_ylabel("Mean Held-Out PSNR (dB, views 100–105)", fontsize=8.8)
    ax.set_title(f"smolNeRF Rate–Distortion Frontier ({len(results)} verified submissions, {len(pareto)} Pareto points)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.9, ncol=1)
    fig.tight_layout()
    out = OUT_DIR / "pareto_frontier.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Wrote {out} ({len(results)} subs, {len(pareto)} Pareto)")


def make_gt_grid(imgs, poses, focal):
    models = [
        ("r3_nosym_20db.py", "619 B\n(20.85 dB)"),
        ("r5_s1k_neus.py", "997 B\n(22.40 dB)"),
        ("r6_hash_2500b.py", "2,525 B\n(24.28 dB)"),
        ("r6_subpng.py", "7,875 B\n(28.66 dB)"),
        ("r6_studio.py", "24,505 B\n(31.59 dB)"),
    ]
    evals = []
    for fname, lbl in models:
        r = E.evaluate_submission(ROOT / "submissions" / fname, imgs, poses, focal)
        evals.append((lbl, r))

    view_idxs = [0, 1, 4, 5]  # 79°, 47°, 7°, 27°
    elevs = [math.degrees(math.asin(float(poses[k][2, 3]) / float(np.linalg.norm(poses[k][:3, 3])))) for k in range(len(poses))]
    ncols = 1 + len(models) + 1  # GT + 5 models + |GT-24.5KB|x10
    nrows = len(view_idxs)

    fig, axes = plt.subplots(nrows, ncols, figsize=(9.8, 5.7))
    col_titles = ["Ground Truth"] + [m[1] for m in models] + ["|GT − 24.5 KB|\n× 10 error"]
    for c_idx, ct in enumerate(col_titles):
        axes[0, c_idx].set_title(ct, fontsize=8.0, fontweight="bold", pad=6)

    for r_idx, vk in enumerate(view_idxs):
        gt = np.clip(imgs[vk], 0.0, 1.0)
        axes[r_idx, 0].imshow(gt, interpolation="nearest")
        axes[r_idx, 0].set_ylabel(f"V{100+vk}\n({elevs[vk]:.0f}°)", fontsize=7.8, fontweight="bold", rotation=0, labelpad=26, va="center")
        for m_idx, (_, res) in enumerate(evals):
            pr = np.clip(res["preds"][vk], 0.0, 1.0)
            ax = axes[r_idx, 1 + m_idx]
            ax.imshow(pr, interpolation="nearest")
            ax.text(0.5, 0.03, f"{res['psnrs'][vk]:.2f} dB", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=6.5, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", fc=(0, 0, 0, 0.65), ec="none"))
        # Error map for 24,505 B Studio
        pr_s = np.clip(evals[-1][1]["preds"][vk], 0.0, 1.0)
        diff = np.clip(np.abs(gt - pr_s).mean(-1) * 10.0, 0.0, 1.0)
        err_rgb = np.stack([diff, diff ** 1.4 * 0.47, diff ** 2.2 * 0.31], axis=-1)
        ax_e = axes[r_idx, -1]
        ax_e.imshow(err_rgb, interpolation="nearest")
        for c_idx in range(ncols):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            for sp in axes[r_idx, c_idx].spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.6)

    fig.subplots_adjust(wspace=0.05, hspace=0.08, left=0.08, right=0.99, top=0.90, bottom=0.02)
    out = OUT_DIR / "gt_comparison_grid.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Wrote {out}")


def make_rans_cascade(imgs, poses, focal):
    path = ROOT / "submissions" / "r6_studio.py"
    raw, src = E.audit_source(path)
    fn = E.load_renderer(src, path)
    ns = fn.__globals__
    S_arr = np.asarray(ns["S"], dtype=np.int64)
    F_arr = np.asarray(ns["F"], dtype=np.float64)
    emp = np.bincount(S_arr, minlength=49).astype(np.float64) / len(S_arr)
    cdf = F_arr / F_arr.sum()

    weights = sum(len(a or b or c) for a, b, c in re.findall(r'rb"""(.*?)"""|rb\'\'\'(.*?)\'\'\'|rb"(.*?)"', src, re.S))
    code_b = len(raw) - weights
    m_off = re.search(r"s=a\[(\d+):\]", src)
    io_b = int(m_off.group(1))
    hid_b = weights - io_b
    n_hid = int(np.asarray(ns["W"]).size)
    n_io = int(np.asarray(ns["I"]).size + np.asarray(ns["B"]).size)
    n_tot = n_hid + n_io
    fp32_hid_b = n_hid * 4
    fixed_b95_hid = int(math.ceil(n_hid / 7.0)) * 6  # exact 49^7 < 95^6 packing (24,774 B)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): 49-level empirical histogram + 1-float Gaussian prior
    xs = np.arange(49)
    ax1.bar(xs, emp * 100.0, width=0.82, color="#0ea5e9", alpha=0.82, edgecolor="none", label=f"Empirical ({n_hid:,} hidden weights)")
    ax1.plot(xs, cdf * 100.0, color="#dc2626", lw=2.0, label=r"1-float Gaussian kernel ($\tau = 0.30$)")
    ax1.set_xlim(-1, 49)
    ax1.set_xticks([0, 12, 24, 36, 48])
    ax1.set_xticklabels(["−1.0\n(bin 0)", "−0.5", "0.0\n(bin 24)", "+0.5", "+1.0\n(bin 48)"], fontsize=7.6)
    ax1.set_ylabel("Share of hidden weights (%)", fontsize=8.5)
    ax1.set_title("(a) 49-level hidden weight distribution (r6_studio.py)", fontsize=9.2, fontweight="bold", pad=8)
    ax1.grid(axis="y", lw=0.6)
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax1.tick_params(axis="y", labelsize=7.6)

    # Panel (b): Bits-per-weight waterfall (first 3 bars strictly hidden-only!)
    bpw_fp32 = 32.0
    bpw_b95 = fixed_b95_hid * 8.0 / n_hid
    bpw_rans = hid_b * 8.0 / n_hid
    bpw_tot = len(raw) * 8.0 / n_tot
    sav_pct = (1.0 - hid_b / fixed_b95_hid) * 100.0
    labels = ["Raw fp32\n(hidden)", "Fixed base-95\n(49⁷<95⁶)", "rANS95\n(hidden)", "Entire .py\n(incl. code)"]
    vals = [bpw_fp32, bpw_b95, bpw_rans, bpw_tot]
    cols = ["#6366f1", "#059669", "#dc2626", "#0f172a"]
    bars = ax2.bar(np.arange(4), vals, width=0.58, color=cols, alpha=0.9)
    for b, v, extra in zip(bars, vals, [f"{fp32_hid_b/1000:.1f} KB", f"{fixed_b95_hid/1000:.1f} KB", f"{hid_b/1000:.1f} KB\n(−{sav_pct:.1f}%)", f"{len(raw)/1000:.1f} KB"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f} b/w\n{extra}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#0f172a")
    ax2.set_ylim(0, 41.0)
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("ASCII bits per weight (b/w)", fontsize=8.5)
    ax2.set_title("(b) Compression cascade & file breakdown", fontsize=9.2, fontweight="bold", pad=8)
    ax2.grid(axis="y", lw=0.6)
    ax2.tick_params(axis="y", labelsize=7.6)

    # Small exact breakdown note inside top-right of panel (b)
    ax2.text(
        0.98, 0.94,
        f"Total = {len(raw):,} B\nCode: {code_b:,} B (5.0%)\nI/O: {io_b:,} B (7.0%)\nHidden: {hid_b:,} B (88.0%)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", lw=0.7),
    )

    fig.tight_layout(w_pad=2.2)
    out = OUT_DIR / "rans95_cascade.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    imgs, poses, focal = E.load_test_data()
    raw_b, mean_png = E.single_image_refs(imgs)
    make_pareto(imgs, poses, focal, raw_b, mean_png)
    make_gt_grid(imgs, poses, focal)
    make_rans_cascade(imgs, poses, focal)


if __name__ == "__main__":
    main()
