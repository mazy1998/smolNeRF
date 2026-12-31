#!/usr/bin/env python3
"""Generate verified Pareto frontier plot covering Round 1/2 + Round 3 100% Zero-Symmetry NeRFs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import eval as E


def classify(name: str) -> str:
    if name.startswith("r6_"):
        return "Round 6 FINALE ZERO-SYM (no abs)"
    if name.startswith("r4_") or name.startswith("r5_"):
        return "Round 4-5 ZERO-SYM (NeuS/rANS)"
    if name.startswith("r3_nosym_"):
        return "Round 3 ZERO-SYMMETRY (no abs(x))"
    if name.startswith("hq_"):
        return "Round 2 HQ (soft sym / u84)"
    if "res" in name:
        return "0-byte Reservoir (hard sym)"
    if name.startswith("r2_ultra"):
        return "Round 2 Ultra-Smol (hard sym)"
    if name.startswith("r2_hifi"):
        return "Round 2 High-Fi (hard sym)"
    return "Round 1 SIREN / Golf"


def main():
    test_images, test_poses, focal = E.load_test_data()
    raw_bytes, mean_png = E.single_image_refs(test_images)

    results = []
    for f in sorted((ROOT / "submissions").glob("*.py")):
        if f.name.startswith("_"):
            continue
        try:
            r = E.evaluate_submission(f, test_images, test_poses, focal, do_render=False)
            results.append(r)
        except Exception as e:
            print(f"SKIP {f.name}: {e}")

    pareto = E.compute_pareto(results)
    pareto_names = {r["name"] for r in pareto}

    plt.rcParams.update({
        "figure.facecolor": "#090C12",
        "axes.facecolor": "#101521",
        "axes.edgecolor": "#2A3346",
        "axes.labelcolor": "#E5E7EB",
        "text.color": "#F3F4F6",
        "xtick.color": "#9CA3AF",
        "ytick.color": "#9CA3AF",
        "grid.color": "#1E2636",
        "font.family": "DejaVu Sans",
    })

    fig, ax = plt.subplots(figsize=(11.4, 6.6), dpi=150)

    palette = {
        "Round 1 SIREN / Golf": ("#64748B", "o", 38),
        "0-byte Reservoir (hard sym)": ("#C084FC", "o", 55),
        "Round 2 Ultra-Smol (hard sym)": ("#A3E635", "o", 55),
        "Round 2 High-Fi (hard sym)": ("#FBBF24", "o", 55),
        "Round 2 HQ (soft sym / u84)": ("#38BDF8", "o", 62),
        "Round 3 ZERO-SYMMETRY (no abs(x))": ("#34D399", "D", 90),
        "Round 4-5 ZERO-SYM (NeuS/rANS)": ("#FB923C", "P", 110),
        "Round 6 FINALE ZERO-SYM (no abs)": ("#FDE047", "*", 280),
    }

    for group, (color, marker, sz) in palette.items():
        pts = [r for r in results if classify(r["name"]) == group]
        if not pts:
            continue
        for r in pts:
            is_hi = group.startswith("Round 3") or group.startswith("Round 4") or group.startswith("Round 6")
            is_p = r["name"] in pareto_names
            ax.scatter(
                r["bytes"], r["psnr_mean"],
                s=sz if (is_hi or is_p) else 34,
                c=color,
                marker=marker,
                alpha=0.98 if (is_hi or is_p) else 0.40,
                edgecolors="#FFFFFF" if (group.startswith("Round 6") or is_p) else "none",
                linewidths=1.0 if group.startswith("Round 6") else 0.7,
                zorder=8 if group.startswith("Round 6") else (6 if is_hi else 4),
            )
        ax.scatter([], [], s=sz if marker == "*" else 65, c=color, marker=marker, edgecolors="#FFFFFF" if marker == "*" else "none", linewidths=0.7, label=group)

    px = [r["bytes"] for r in pareto]
    py = [r["psnr_mean"] for r in pareto]
    ax.step(px, py, where="post", color="#FDE047", linewidth=1.9, alpha=0.85, zorder=3, label="Overall Pareto frontier")

    for y_t, col, txt in [
        (20.0, "#A3E635", "20 dB"),
        (22.0, "#FBBF24", "22 dB"),
        (24.0, "#38BDF8", "24 dB"),
        (27.0, "#FB7185", "27 dB"),
        (30.0, "#F472B6", "30 dB"),
        (31.0, "#34D399", "31 dB"),
    ]:
        ax.axhline(y_t, color=col, linestyle="--", linewidth=0.85, alpha=0.35)
        ax.text(420, y_t + 0.14, txt, color=col, fontsize=7.8, ha="left", va="bottom", alpha=0.82)

    # Clean non-overlapping vertical reference lines
    ax.axvline(mean_png, color="#F472B6", linestyle=":", linewidth=1.4, alpha=0.85)
    ax.text(mean_png * 0.88, 18.2, f"1 test PNG\n({int(round(mean_png)):,} B)", color="#F472B6", fontsize=7.8, ha="right", va="bottom")

    ax.axvline(raw_bytes, color="#F87171", linestyle=":", linewidth=1.4, alpha=0.85)
    ax.text(raw_bytes * 1.12, 18.2, f"1 raw img\n({raw_bytes:,} B)", color="#F87171", fontsize=7.8, ha="left", va="bottom")

    tiny_nerf_b = 1927184
    full_nerf_b = 4766752
    ax.axvline(tiny_nerf_b, color="#38BDF8", linestyle="-.", linewidth=1.6, alpha=0.90)
    ax.text(tiny_nerf_b * 0.88, 27.2, "Original tiny_nerf\n8x256 fp32 (1.93 MB)", color="#38BDF8", fontsize=8.0, ha="right", va="top", fontweight="bold")

    ax.axvline(full_nerf_b, color="#C084FC", linestyle="-.", linewidth=1.6, alpha=0.90)
    ax.text(full_nerf_b * 0.88, 24.4, "Full ECCV 2020 NeRF\ncoarse+fine (4.77 MB)", color="#C084FC", fontsize=8.0, ha="right", va="top", fontweight="bold")

    by_name = {r["name"]: r for r in results}
    key_labels = {
        "r3_nosym_20db": ("R3 619 B\n20.85 dB", (14, -26), "#34D399", "left"),
        "r5_s1k_neus": ("R5 NeuS\n997 B, 22.40 dB", (14, -24), "#FB923C", "left"),
        "r6_s1k_neus": ("R6 992 B\n22.33 dB", (14, 18), "#FDE047", "left"),
        "r3_nosym_2500b": ("R3 2,591 B\n23.00 dB", (14, -26), "#34D399", "left"),
        "r6_hash_2500b": ("R6 Hashed+NeuS\n2,525 B, 24.28 dB", (-16, 22), "#FDE047", "center"),
        "r3_nosym_subpng": ("R3 Sub-PNG\n7,790 B, 27.80 dB", (-16, -32), "#34D399", "right"),
        "r6_subpng": ("R6 Sub-PNG\n7,875 B, 28.66 dB", (14, 22), "#FDE047", "left"),
        "r3_nosym_studio": ("R3 Studio\n24,491 B, 31.10 dB", (-24, -30), "#34D399", "right"),
        "r6_studio": ("R6 Studio L=4\n24,505 B, 31.59 dB", (18, 12), "#FDE047", "left"),
    }
    for name, (txt, (dx, dy), col, ha) in key_labels.items():
        if name not in by_name:
            continue
        r = by_name[name]
        ax.annotate(
            txt,
            (r["bytes"], r["psnr_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.9,
            fontweight="bold",
            color=col,
            ha=ha,
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.72, lw=1.0),
            zorder=7,
        )

    ax.set_xscale("log")
    ax.set_xlim(380, 7500000)
    ax.set_ylim(17.7, 33.0)
    ticks = [400, 1000, 3000, 8000, 30000, 100000, 500000, 2000000, 5000000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["400 B", "1 KB", "3 KB", "8 KB", "30 KB", "100 KB", "500 KB", "2 MB", "5 MB"])
    ax.grid(True, which="major", linewidth=0.7)
    ax.set_xlabel("Total Self-Contained File Size (bytes, log scale — code + weights; see videos for TRUE LINEAR area!)", fontsize=10.0, labelpad=8)
    ax.set_ylabel("Mean Held-Out Test PSNR (dB, views 100-105)", fontsize=10.5, labelpad=8)
    ax.set_title("smolNeRF Pareto Frontier — Round 6 Zero-Symmetry Finale (★) vs Rounds 1–5 & Standard NeRF", fontsize=12.1, fontweight="bold", pad=14)
    ax.legend(loc="lower right", frameon=True, facecolor="#0D111A", edgecolor="#2A3346", fontsize=7.9)

    out_path = ROOT / "renders" / "pareto_frontier.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path} ({len(results)} verified submissions, {len(pareto)} Pareto points)")


if __name__ == "__main__":
    main()
