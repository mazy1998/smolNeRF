#!/usr/bin/env python3
"""Generate a tweet-style 1080x1080 30fps H.264 showcase MP4 for smolNeRF."""

from __future__ import annotations

import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import eval as E

W, H = 1080, 1080
FPS = 30

# Palette (inspired by @wangyenjen 87-byte Jelly video)
BG = (11, 14, 20)
CARD = (19, 24, 35)
BORDER = (42, 51, 70)
WHITE = (243, 244, 246)
MUTED = (156, 163, 175)
DIM = (107, 114, 128)
LIME = (163, 230, 53)
LIME_BG = (38, 56, 18)
CYAN = (56, 189, 248)
CYAN_BG = (16, 42, 61)
AMBER = (251, 191, 36)
PINK = (244, 114, 182)
RED = (248, 113, 113)

ULTRA_PATH = ROOT / "submissions" / "r2_ultra_h8l9_27.py"
HIFI_PATH = ROOT / "submissions" / "r2_hifi_h18l8_d40_pol.py"
OUT_MP4 = ROOT / "renders" / "smolnerf_showcase.mp4"


def load_font(paths: list[str], size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    for p in paths:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size, index=index)
            except Exception:
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


SANS_PATHS = ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/SFNS.ttf"]
MONO_PATHS = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New.ttf"]

F_HUGE = load_font(SANS_PATHS, 112, index=1)
F_TITLE = load_font(SANS_PATHS, 60, index=1)
F_SUB = load_font(SANS_PATHS, 28, index=0)
F_LABEL = load_font(SANS_PATHS, 24, index=1)
F_MED = load_font(SANS_PATHS, 22, index=0)
F_SM = load_font(SANS_PATHS, 18, index=0)
F_SM_B = load_font(SANS_PATHS, 18, index=1)
F_MONO_LG = load_font(MONO_PATHS, 24, index=1)
F_MONO = load_font(MONO_PATHS, 20, index=0)
F_MONO_SM = load_font(MONO_PATHS, 17, index=0)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def centered_text(draw: ImageDraw.ImageDraw, y: float, text: str, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    draw.text(((W - tw) / 2, y), text, font=font, fill=fill)


def pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font, fg, bg, outline=None, pad_x=16, pad_y=8) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    rw, rh = tw + 2 * pad_x, th + 2 * pad_y
    draw.rounded_rectangle([x, y, x + rw, y + rh], radius=rh // 2, fill=bg, outline=outline or fg, width=1)
    draw.text((x + pad_x, y + pad_y - bb[1]), text, font=font, fill=fg)
    return rw


def pre_render_turntable(fn, focal: float, n_frames: int = 72, elev_deg: float = -30.0) -> list[Image.Image]:
    radius = 4.0311284
    imgs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(n_frames):
            th = k * (360.0 / n_frames)
            pose = E.pose_spherical(th, elev_deg, radius)
            out = np.clip(np.asarray(fn(pose, float(focal)), dtype=np.float32), 0.0, 1.0)
            imgs.append(Image.fromarray((out * 255.0).astype(np.uint8)))
    return imgs


def draw_header(draw: ImageDraw.ImageDraw, kicker: str, page: str):
    draw.text((54, 42), kicker, font=F_MONO_SM, fill=DIM)
    bb = draw.textbbox((0, 0), page, font=F_MONO_SM)
    draw.text((W - 54 - (bb[2] - bb[0]), 42), page, font=F_MONO_SM, fill=DIM)
    draw.line([(54, 72), (W - 54, 72)], fill=BORDER, width=1)


def main():
    print("Loading test data and evaluating champions...")
    test_images, test_poses, focal = E.load_test_data()
    raw_bytes, mean_png = E.single_image_refs(test_images)

    u_raw, u_src = E.audit_source(ULTRA_PATH)
    h_raw, h_src = E.audit_source(HIFI_PATH)
    u_fn = E.load_renderer(u_src, ULTRA_PATH)
    h_fn = E.load_renderer(h_src, HIFI_PATH)

    u_res = E.evaluate_submission(ULTRA_PATH, test_images, test_poses, focal)
    h_res = E.evaluate_submission(HIFI_PATH, test_images, test_poses, focal)

    # Locate exact learned weight bytes span inside rb"..." of r2_ultra_h8l9_27.py
    marker = 'rb"'
    s_idx = u_src.index(marker) + len(marker)
    e_idx = u_src.index('"', s_idx)
    weight_range = range(s_idx, e_idx)
    n_learned = len(weight_range)
    n_total = len(u_raw)
    n_code = n_total - n_learned
    print(f"Ultra: {ULTRA_PATH.name} | {n_total} B ({n_code} code + {n_learned} learned) | {u_res['psnr_mean']:.2f} dB")
    print(f"HiFi : {HIFI_PATH.name} | {h_res['bytes']} B | {h_res['psnr_mean']:.2f} dB")

    n_tt = 72
    print(f"Pre-rendering {n_tt} turntable frames for Ultra...")
    u_tt = pre_render_turntable(u_fn, focal, n_frames=n_tt)
    print(f"Pre-rendering {n_tt} turntable frames for HiFi...")
    h_tt = pre_render_turntable(h_fn, focal, n_frames=n_tt)

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def emit(img: Image.Image):
        proc.stdin.write(img.tobytes())

    # ---------------------------------------------------------
    # SCENE 1: Title Card + Live Rotating Ultra-Smol Dozer (0..3.5s = 105 fr)
    # ---------------------------------------------------------
    n_s1 = 105
    for i in range(n_s1):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "SMOLNERF  /  PURE NUMPY  /  TINY-NERF LEGO", "01 / 04")

        # Turntable hero preview in rounded card
        fr = u_tt[(i * 1) % n_tt].resize((410, 410), Image.Resampling.BICUBIC)
        cx0, cy0 = (W - 410) // 2, 108
        draw.rounded_rectangle([cx0 - 6, cy0 - 6, cx0 + 416, cy0 + 416], radius=24, fill=(0, 0, 0), outline=BORDER, width=2)
        img.paste(fr, (cx0, cy0))

        # Big headline
        centered_text(draw, 548, "Pure NeRF in", F_SUB, MUTED)

        num_txt = f"{n_total}"
        unit_txt = " bytes"
        nb = draw.textbbox((0, 0), num_txt, font=F_HUGE)
        ub = draw.textbbox((0, 0), unit_txt, font=F_TITLE)
        total_w = (nb[2] - nb[0]) + (ub[2] - ub[0])
        sx = (W - total_w) / 2
        draw.text((sx, 578), num_txt, font=F_HUGE, fill=LIME)
        draw.text((sx + (nb[2] - nb[0]), 624), unit_txt, font=F_TITLE, fill=WHITE)

        centered_text(
            draw,
            720,
            f"{u_res['psnr_mean']:.2f} dB held-out PSNR.  Weights & raymarcher included.",
            F_SUB,
            WHITE,
        )

        # Badges
        badges = [
            (f"{raw_bytes/n_total:.1f}x smaller than 1 raw img", LIME, LIME_BG),
            (f"{mean_png/n_total:.1f}x smaller than 1 PNG", CYAN, CYAN_BG),
            (f"{u_res['ms_mean']:.0f} ms / frame", AMBER, (46, 36, 12)),
        ]
        widths = []
        for txt, _, _ in badges:
            bb = draw.textbbox((0, 0), txt, font=F_SM_B)
            widths.append(bb[2] - bb[0] + 32)
        bx = (W - (sum(widths) + 18 * (len(badges) - 1))) // 2
        for (txt, fg, bg), bw in zip(badges, widths):
            pill(draw, bx, 800, txt, F_SM_B, fg, bg)
            bx += bw + 18

        centered_text(draw, 895, "Also achieved: 832 B at 22.00 dB PSNR (sub-1 KB!)", F_MED, AMBER)
        centered_text(draw, 955, "Printable ASCII only  •  Only numpy allowed  •  6 locked test views", F_SM, DIM)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 2: Animated Byte-by-Byte Grid (3.5..8.5s = 150 fr)
    # ---------------------------------------------------------
    n_s2 = 150
    cols = 29
    cell_w, cell_h = 33, 33
    gap = 1
    grid_w = cols * cell_w + (cols - 1) * gap
    gx0 = (W - grid_w) // 2
    gy0 = 232
    total_chars = len(u_src)

    for i in range(n_s2):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "INSIDE THE PROGRAM  /  R2_ULTRA_H8L9_27.PY", "02 / 04")

        draw.text((54, 96), f"Inside {n_total} bytes", font=F_TITLE, fill=WHITE)

        # Legend
        draw.rectangle([56, 180, 74, 198], fill=CYAN)
        draw.text((84, 177), f"{n_code} bytes of code ({n_code/n_total*100:.0f}%)", font=F_MONO, fill=CYAN)
        draw.rectangle([420, 180, 438, 198], fill=LIME)
        draw.text((448, 177), f"{n_learned} learned bytes ({n_learned/n_total*100:.0f}%)", font=F_MONO, fill=LIME)

        # Sweep reveal animation for learned weights (frames 15..95)
        prog = ease_out((i - 12) / 82.0)
        lit_weights = int(prog * n_learned)

        w_seen = 0
        for idx, ch in enumerate(u_src):
            r = idx // cols
            c = idx % cols
            x0 = gx0 + c * (cell_w + gap)
            y0 = gy0 + r * (cell_h + gap)
            disp = "↵" if ch == "\n" else ("·" if ch == " " else ch)
            if idx in weight_range:
                if w_seen < lit_weights:
                    fill_box = LIME_BG
                    edge_box = LIME
                    fill_txt = LIME
                else:
                    fill_box = (20, 26, 20)
                    edge_box = (55, 75, 35)
                    fill_txt = (120, 145, 95)
                w_seen += 1
            else:
                fill_box = CYAN_BG
                edge_box = (30, 68, 96)
                fill_txt = WHITE
            draw.rounded_rectangle([x0, y0, x0 + cell_w, y0 + cell_h], radius=4, fill=fill_box, outline=edge_box, width=1)
            bb = draw.textbbox((0, 0), disp, font=F_MONO_SM)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            draw.text((x0 + (cell_w - tw) / 2, y0 + (cell_h - th) / 2 - bb[1]), disp, font=F_MONO_SM, fill=fill_txt)

        # Footer explanation card
        fy = 842
        draw.rounded_rectangle([54, fy, W - 54, fy + 186], radius=16, fill=CARD, outline=BORDER, width=1)
        draw.text((82, fy + 20), "HOW 140 LEARNED BYTES BECOME A 3D LEGO BULLDOZER", font=F_SM_B, fill=AMBER)
        draw.text((82, fy + 56), "1. Weight-tied SIREN (H=8, L=9):  h = sin(h @ W + b)  repeated 8x", font=F_MONO_SM, fill=WHITE)
        draw.text((82, fy + 90), "2. X-mirror symmetry:  X.T[0] = abs(X.T[0])  (halves parameters)", font=F_MONO_SM, fill=WHITE)
        draw.text((82, fy + 124), "3. Direct-alpha march + sun shading:  o += (rgb - o)*a,  *(1 + t@s)", font=F_MONO_SM, fill=LIME)
        draw.text((82, fy + 154), "   + Direct ASCII-byte coordinate descent polish (0 extra bytes!)", font=F_SM, fill=MUTED)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 3: Side-by-Side Live 360 Turntable (8.5..13.5s = 150 fr)
    # ---------------------------------------------------------
    n_s3 = 150
    for i in range(n_s3):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "NOVEL 360° VIEWS  /  NEVER SEEN DURING TRAINING", "03 / 04")

        ang_idx = int((i / n_s3) * n_tt) % n_tt
        ang_deg = (i / n_s3) * 360.0

        centered_text(draw, 98, "Full 360° 3D Orbit", F_TITLE, WHITE)
        centered_text(draw, 174, f"Azimuth {ang_deg:05.1f}°  •  Elevation 30°  •  Radius 4.03", F_MONO, MUTED)

        # Two side-by-side 450x450 cards
        card_s = 450
        gap_c = 54
        lx = (W - (2 * card_s + gap_c)) // 2
        rx = lx + card_s + gap_c
        cy = 248

        draw.rounded_rectangle([lx - 4, cy - 4, lx + card_s + 4, cy + card_s + 4], radius=18, fill=(0, 0, 0), outline=LIME, width=2)
        draw.rounded_rectangle([rx - 4, cy - 4, rx + card_s + 4, cy + card_s + 4], radius=18, fill=(0, 0, 0), outline=AMBER, width=2)

        img.paste(u_tt[ang_idx].resize((card_s, card_s), Image.Resampling.BICUBIC), (lx, cy))
        img.paste(h_tt[ang_idx].resize((card_s, card_s), Image.Resampling.BICUBIC), (rx, cy))

        # Captions under each
        draw.rounded_rectangle([lx, 728, lx + card_s, 868], radius=14, fill=CARD, outline=BORDER, width=1)
        draw.text((lx + 22, 746), "ULTRA-SMOL  (>= 20 dB)", font=F_SM_B, fill=LIME)
        draw.text((lx + 22, 776), f"{u_res['bytes']} B  •  {u_res['psnr_mean']:.2f} dB", font=F_LABEL, fill=WHITE)
        draw.text((lx + 22, 816), f"{u_res['bytes']/raw_bytes*100:.2f}% of 1 raw img  •  {u_res['ms_mean']:.0f} ms/fr", font=F_SM, fill=MUTED)

        draw.rounded_rectangle([rx, 728, rx + card_s, 868], radius=14, fill=CARD, outline=BORDER, width=1)
        draw.text((rx + 22, 746), "HIGH-FIDELITY  (>= 22 dB)", font=F_SM_B, fill=AMBER)
        draw.text((rx + 22, 776), f"{h_res['bytes']} B  •  {h_res['psnr_mean']:.2f} dB", font=F_LABEL, fill=WHITE)
        draw.text((rx + 22, 816), f"{h_res['bytes']/raw_bytes*100:.2f}% of 1 raw img  •  {h_res['ms_mean']:.0f} ms/fr", font=F_SM, fill=MUTED)

        # Progress bar
        bx0, bx1, by = 88, W - 88, 928
        draw.rounded_rectangle([bx0, by, bx1, by + 12], radius=6, fill=(28, 35, 50))
        fill_x = int(bx0 + (bx1 - bx0) * ((i + 1) / n_s3))
        draw.rounded_rectangle([bx0, by, max(bx0 + 12, fill_x), by + 12], radius=6, fill=LIME)
        centered_text(draw, 962, "Every pixel raymarched live in pure NumPy from printable ASCII", F_MED, MUTED)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 4: All 6 Held-Out Test Views + Size Comparison (13.5..18.5s = 150 fr)
    # ---------------------------------------------------------
    n_s4 = 150
    for i in range(n_s4):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "LOCKED HELD-OUT TEST SET  /  VIEWS 100–105", "04 / 04")

        centered_text(draw, 94, "6 Held-Out Test Views", F_TITLE, WHITE)

        cell = 132
        pgap = 12
        row_label_w = 134
        grid_total_w = row_label_w + 6 * cell + 5 * pgap
        sx0 = (W - grid_total_w) // 2
        sy0 = 186

        rows_info = [
            ("Ground Truth", WHITE, [Image.fromarray((np.clip(test_images[k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], [f"View {100+k}" for k in range(6)]),
            (f"{u_res['bytes']} B NeRF", LIME, [Image.fromarray((np.clip(u_res['preds'][k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], [f"{u_res['psnrs'][k]:.1f} dB" for k in range(6)]),
            (f"{h_res['bytes']} B NeRF", AMBER, [Image.fromarray((np.clip(h_res['preds'][k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], [f"{h_res['psnrs'][k]:.1f} dB" for k in range(6)]),
        ]

        for r_idx, (label, col, imgs_row, caps) in enumerate(rows_info):
            ry = sy0 + r_idx * (cell + 34)
            draw.text((sx0, ry + cell // 2 - 12), label, font=F_SM_B, fill=col)
            for k in range(6):
                px = sx0 + row_label_w + k * (cell + pgap)
                im_s = imgs_row[k].resize((cell, cell), Image.Resampling.BICUBIC)
                draw.rounded_rectangle([px - 2, ry - 2, px + cell + 2, ry + cell + 2], radius=8, fill=(0, 0, 0), outline=BORDER, width=1)
                img.paste(im_s, (px, ry))
                bb = draw.textbbox((0, 0), caps[k], font=F_MONO_SM)
                draw.text((px + (cell - (bb[2] - bb[0])) / 2, ry + cell + 6), caps[k], font=F_MONO_SM, fill=col if r_idx > 0 else MUTED)

        # Size comparison card (animated bars!)
        cy_bar = 716
        draw.rounded_rectangle([54, cy_bar, W - 54, cy_bar + 276], radius=18, fill=CARD, outline=BORDER, width=1)
        draw.text((84, cy_bar + 22), "TOTAL SIZE COMPARISON  (ENTIRE 3D MODEL vs 1 SINGLE IMAGE)", font=F_SM_B, fill=WHITE)

        bar_prog = ease_out(i / 45.0)
        bars = [
            (f"smolNeRF {u_res['bytes']} B ({u_res['psnr_mean']:.2f} dB)", u_res["bytes"], LIME, f"{raw_bytes/u_res['bytes']:.1f}× smaller"),
            (f"smolNeRF {h_res['bytes']} B ({h_res['psnr_mean']:.2f} dB)", h_res["bytes"], AMBER, f"{raw_bytes/h_res['bytes']:.1f}× smaller"),
            (f"1 single test PNG ({int(round(mean_png)):,} B)", mean_png, PINK, f"{raw_bytes/mean_png:.1f}× smaller"),
            (f"1 raw 100×100×3 img ({raw_bytes:,} B)", raw_bytes, RED, "baseline"),
        ]
        max_bar_w = 540
        bx_start = 392
        for bi, (blab, bval, bcol, bnote) in enumerate(bars):
            by = cy_bar + 70 + bi * 48
            draw.text((84, by + 4), blab, font=F_SM, fill=bcol if bi < 2 else MUTED)
            # Log-scaled bar visually readable for 487 vs 30,000, wait: linear makes the compression shock pop more!
            # Use sqrt scale or linear with min 10px so 487 B looks dramatically tiny!
            bw = max(10, int(max_bar_w * (bval / raw_bytes) * bar_prog))
            draw.rounded_rectangle([bx_start, by + 4, bx_start + max_bar_w, by + 26], radius=6, fill=(24, 30, 44))
            draw.rounded_rectangle([bx_start, by + 4, bx_start + bw, by + 26], radius=6, fill=bcol)
            if bi < 2:
                draw.text((bx_start + bw + 12, by + 4), bnote, font=F_SM_B, fill=bcol)
            else:
                draw.text((bx_start + max_bar_w + 12, by + 4), bnote, font=F_SM, fill=DIM)

        centered_text(draw, 1018, "smolNeRF  •  487 B @ 20.11 dB  •  832 B @ 22.00 dB  •  Pure Python + NumPy", F_MONO_SM, DIM)
        emit(img)

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{stderr}")
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Saved {OUT_MP4} ({size_mb:.2f} MB, {n_s1+n_s2+n_s3+n_s4} frames @ {FPS} fps)")


if __name__ == "__main__":
    main()
