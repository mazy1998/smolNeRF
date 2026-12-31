#!/usr/bin/env python3
"""Dedicated 1080x1080 30fps H.264 showcase MP4 starring hq_t28_l8.py (2,241 B, 23.11 dB)."""

from __future__ import annotations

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
AMBER_BG = (52, 38, 12)
PURPLE = (192, 132, 252)
PURPLE_BG = (42, 24, 58)
PINK = (244, 114, 182)
RED = (248, 113, 113)

MAIN_PATH = ROOT / "submissions" / "hq_t28_l8.py"
COMP_PATH = ROOT / "submissions" / "hq_b24_2x3_s.py"
OUT_MP4 = ROOT / "renders" / "smolnerf_2241b.mp4"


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


SANS = ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/SFNS.ttf"]
MONO = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New.ttf"]

F_HUGE = load_font(SANS, 102, index=1)
F_TITLE = load_font(SANS, 56, index=1)
F_SUB = load_font(SANS, 27, index=0)
F_LABEL = load_font(SANS, 22, index=1)
F_MED = load_font(SANS, 20, index=0)
F_SM = load_font(SANS, 17, index=0)
F_SM_B = load_font(SANS, 17, index=1)
F_MONO = load_font(MONO, 19, index=0)
F_MONO_SM = load_font(MONO, 16, index=0)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def centered_text(draw: ImageDraw.ImageDraw, y: float, text: str, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    draw.text(((W - (bb[2] - bb[0])) / 2, y), text, font=font, fill=fill)


def pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font, fg, bg, pad_x=16, pad_y=8) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    rw = (bb[2] - bb[0]) + 2 * pad_x
    rh = (bb[3] - bb[1]) + 2 * pad_y
    draw.rounded_rectangle([x, y, x + rw, y + rh], radius=rh // 2, fill=bg, outline=fg, width=1)
    draw.text((x + pad_x, y + pad_y - bb[1]), text, font=font, fill=fg)
    return rw


def draw_header(draw: ImageDraw.ImageDraw, kicker: str, page: str):
    draw.text((54, 40), kicker, font=F_MONO_SM, fill=DIM)
    bb = draw.textbbox((0, 0), page, font=F_MONO_SM)
    draw.text((W - 54 - (bb[2] - bb[0]), 40), page, font=F_MONO_SM, fill=DIM)
    draw.line([(54, 68), (W - 54, 68)], fill=BORDER, width=1)


def pre_render_turntable(fn, focal: float, n_frames: int = 72) -> list[Image.Image]:
    radius = 4.0311284
    imgs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(n_frames):
            th = k * (360.0 / n_frames)
            pose = E.pose_spherical(th, -30.0, radius)
            out = np.clip(np.asarray(fn(pose, float(focal)), dtype=np.float32), 0.0, 1.0)
            imgs.append(Image.fromarray((out * 255.0).astype(np.uint8)))
    return imgs


def main():
    print("Loading test data and evaluating hq_t28_l8.py & hq_b24_2x3_s.py...")
    test_images, test_poses, focal = E.load_test_data()
    raw_bytes, mean_png = E.single_image_refs(test_images)

    m_raw, m_src = E.audit_source(MAIN_PATH)
    c_raw, c_src = E.audit_source(COMP_PATH)
    m_fn = E.load_renderer(m_src, MAIN_PATH)
    c_fn = E.load_renderer(c_src, COMP_PATH)

    m_res = E.evaluate_submission(MAIN_PATH, test_images, test_poses, focal)
    c_res = E.evaluate_submission(COMP_PATH, test_images, test_poses, focal)
    print(f"Main: {MAIN_PATH.name} | {m_res['bytes']} B | {m_res['psnr_mean']:.2f} dB | {m_res['ms_mean']:.0f} ms/fr")
    print(f"Comp: {COMP_PATH.name} | {c_res['bytes']} B | {c_res['psnr_mean']:.2f} dB | {c_res['ms_mean']:.0f} ms/fr")

    # Locate exact rb"""...""" payload span inside hq_t28_l8.py
    mk = 'rb"""'
    s_idx = m_src.index(mk) + len(mk)
    e_idx = m_src.index('"""', s_idx)
    io_end = s_idx + 426
    b_end = io_end + 56
    h_end = b_end + 784
    assert e_idx == h_end, f"Expected payload 1266 B, got {e_idx - s_idx}"

    n_tt = 72
    print(f"Pre-rendering {n_tt} turntable frames for 2,241 B (hq_t28_l8.py)...")
    m_tt = pre_render_turntable(m_fn, focal, n_frames=n_tt)
    print(f"Pre-rendering {n_tt} turntable frames for 2,570 B (hq_b24_2x3_s.py)...")
    c_tt = pre_render_turntable(c_fn, focal, n_frames=n_tt)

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
    # SCENE 1: Hero Title Card (0..3.5s = 105 fr)
    # ---------------------------------------------------------
    n_s1 = 105
    for i in range(n_s1):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "SMOLNERF  /  HQ_T28_L8.PY  /  PURE NUMPY", "01 / 04")

        fr = m_tt[i % n_tt].resize((450, 450), Image.Resampling.BICUBIC)
        cx0, cy0 = (W - 450) // 2, 102
        draw.rounded_rectangle([cx0 - 6, cy0 - 6, cx0 + 456, cy0 + 456], radius=24, fill=(0, 0, 0), outline=CYAN, width=2)
        img.paste(fr, (cx0, cy0))

        centered_text(draw, 578, "Pure NeRF in", F_SUB, MUTED)
        num_txt = f"{m_res['bytes']:,}"
        unit_txt = " bytes"
        nb = draw.textbbox((0, 0), num_txt, font=F_HUGE)
        ub = draw.textbbox((0, 0), unit_txt, font=F_TITLE)
        sx = (W - ((nb[2] - nb[0]) + (ub[2] - ub[0]))) / 2
        draw.text((sx, 608), num_txt, font=F_HUGE, fill=CYAN)
        draw.text((sx + (nb[2] - nb[0]), 648), unit_txt, font=F_TITLE, fill=WHITE)

        centered_text(draw, 738, f"{m_res['psnr_mean']:.2f} dB held-out PSNR.  Weights & raymarcher included.", F_SUB, WHITE)

        badges = [
            (f"{raw_bytes/m_res['bytes']:.1f}x smaller than 1 raw img", LIME, LIME_BG),
            (f"{mean_png/m_res['bytes']:.1f}x smaller than 1 PNG", CYAN, CYAN_BG),
            ("H=28 · L=8 tied SIREN", AMBER, AMBER_BG),
        ]
        widths = [draw.textbbox((0, 0), t, font=F_SM_B)[2] + 32 for t, _, _ in badges]
        bx = (W - (sum(widths) + 16 * (len(badges) - 1))) // 2
        for (t, fg, bg), bw in zip(badges, widths):
            pill(draw, bx, 818, t, F_SM_B, fg, bg)
            bx += bw + 16

        centered_text(draw, 910, "Trained on all 100 views  •  Scored on 6 locked test views", F_MED, MUTED)
        centered_text(draw, 966, "Printable ASCII only  •  Only numpy allowed  •  Soft X-symmetry  •  N=64 slab", F_SM, DIM)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 2: Full 2,241-Byte Visual Map (3.5..8.5s = 150 fr)
    # ---------------------------------------------------------
    n_s2 = 150
    cols = 61
    rows = (len(m_src) + cols - 1) // cols  # 37 rows
    cw, ch, gap = 14, 14, 2
    gw = cols * cw + (cols - 1) * gap
    gx0 = (W - gw) // 2
    gy0 = 236

    for i in range(n_s2):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "INSIDE 2,241 BYTES  /  EVERY SINGLE BYTE MAPPED", "02 / 04")
        draw.text((54, 86), "Inside 2,241 bytes", font=F_TITLE, fill=WHITE)

        # 4-color legend
        leg = [
            (CYAN, "975 B code (43.5%)"),
            (AMBER, "426 B I/O @ 925-lvl"),
            (PURPLE, "56 B biases"),
            (LIME, "784 B shared 28x28 W"),
        ]
        lx = 56
        for col, txt in leg:
            draw.rectangle([lx, 174, lx + 14, 188], fill=col)
            draw.text((lx + 22, 170), txt, font=F_SM_B, fill=col)
            lx += draw.textbbox((0, 0), txt, font=F_SM_B)[2] + 48

        # Animated reveal across all 2,241 bytes
        prog = ease_out((i - 8) / 86.0)
        lit_count = int(prog * len(m_src))

        for idx, byte in enumerate(m_raw):
            r = idx // cols
            c = idx % cols
            x0 = gx0 + c * (cw + gap)
            y0 = gy0 + r * (ch + gap)
            if idx < s_idx or idx >= e_idx:
                base_col, dim_col = CYAN, (18, 42, 58)
            elif idx < io_end:
                base_col, dim_col = AMBER, (48, 36, 14)
            elif idx < b_end:
                base_col, dim_col = PURPLE, (40, 24, 54)
            else:
                base_col, dim_col = LIME, (28, 44, 16)
            # Modulate brightness slightly by byte value so real structure is visible!
            if idx < lit_count:
                v = 0.62 + 0.38 * ((byte - 32) / 94.0)
                fill_c = tuple(int(ch_v * v) for ch_v in base_col)
            else:
                fill_c = dim_col
            draw.rectangle([x0, y0, x0 + cw, y0 + ch], fill=fill_c)

        # Architecture card
        fy = 848
        draw.rounded_rectangle([54, fy, W - 54, fy + 180], radius=16, fill=CARD, outline=BORDER, width=1)
        draw.text((82, fy + 18), "HOW 1,266 LEARNED BYTES RENDER A 3D LEGO BULLDOZER", font=F_SM_B, fill=AMBER)
        draw.text((82, fy + 52), "1. Soft X-sym input (426 B @ 925-lvl):  h = g = sin([X, |X|] @ I + b0)", font=F_MONO_SM, fill=WHITE)
        draw.text((82, fy + 84), "2. Shared 28x28 W looped 8x (784 B):    for _ in ' '*8: h = sin(h@W+b1+g)", font=F_MONO_SM, fill=LIME)
        draw.text((82, fy + 116), "3. Corrected 49.5 px + ray-box slab:    N=64 midpoints inside Lego bbox", font=F_MONO_SM, fill=CYAN)
        draw.text((82, fy + 146), "   Zero-loss folded 1/rd bbox scaling  •  Pure NumPy  •  No test leakage", font=F_SM, fill=MUTED)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 3: Smooth 360 Orbit (2,241 B Hero vs 2,570 B) (8.5..14.0s = 165 fr)
    # ---------------------------------------------------------
    n_s3 = 165
    for i in range(n_s3):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "NOVEL 360° VIEWS  /  NEVER SEEN DURING TRAINING", "03 / 04")

        ang_idx = int((i / n_s3) * n_tt) % n_tt
        ang_deg = (i / n_s3) * 360.0
        centered_text(draw, 94, "Full 360° 3D Orbit", F_TITLE, WHITE)
        centered_text(draw, 168, f"Azimuth {ang_deg:05.1f}°  •  Elevation 30°  •  Radius 4.03", F_MONO, MUTED)

        # Asymmetric hero focus: 2,241 B larger (480px) on left, 2,570 B (400px) on right
        ls, rs = 480, 400
        gap_c = 52
        lx = (W - (ls + rs + gap_c)) // 2
        rx = lx + ls + gap_c
        ly = 236
        ry = ly + (ls - rs) // 2

        draw.rounded_rectangle([lx - 4, ly - 4, lx + ls + 4, ly + ls + 4], radius=18, fill=(0, 0, 0), outline=CYAN, width=3)
        draw.rounded_rectangle([rx - 4, ry - 4, rx + rs + 4, ry + rs + 4], radius=16, fill=(0, 0, 0), outline=AMBER, width=2)
        img.paste(m_tt[ang_idx].resize((ls, ls), Image.Resampling.BICUBIC), (lx, ly))
        img.paste(c_tt[ang_idx].resize((rs, rs), Image.Resampling.BICUBIC), (rx, ry))

        # Captions
        draw.rounded_rectangle([lx, 742, lx + ls, 876], radius=14, fill=CARD, outline=CYAN, width=1)
        draw.text((lx + 22, 758), "SPOTLIGHT  (H=28, L=8 TIED)", font=F_SM_B, fill=CYAN)
        draw.text((lx + 22, 788), f"{m_res['bytes']:,} B  •  {m_res['psnr_mean']:.2f} dB", font=F_LABEL, fill=WHITE)
        draw.text((lx + 22, 826), f"{raw_bytes/m_res['bytes']:.1f}x smaller than 1 raw img  •  {m_res['ms_mean']:.0f} ms/fr", font=F_SM, fill=MUTED)

        draw.rounded_rectangle([rx, 742, rx + rs, 876], radius=14, fill=CARD, outline=BORDER, width=1)
        draw.text((rx + 20, 758), "NEXT STEP UP (+329 B)", font=F_SM_B, fill=AMBER)
        draw.text((rx + 20, 788), f"{c_res['bytes']:,} B  •  {c_res['psnr_mean']:.2f} dB", font=F_LABEL, fill=WHITE)
        draw.text((rx + 20, 826), "H=24 block 2x3 (+0.98 dB)", font=F_SM, fill=MUTED)

        bx0, bx1, by = 88, W - 88, 932
        draw.rounded_rectangle([bx0, by, bx1, by + 12], radius=6, fill=(28, 35, 50))
        fx = int(bx0 + (bx1 - bx0) * ((i + 1) / n_s3))
        draw.rounded_rectangle([bx0, by, max(bx0 + 12, fx), by + 12], radius=6, fill=CYAN)
        centered_text(draw, 966, "Smooth 360° geometry, cast shadows, and lifted bucket from 1,266 learned bytes", F_MED, MUTED)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 4: All 6 Held-Out Test Views + Size Bars (14.0..19.5s = 165 fr)
    # ---------------------------------------------------------
    n_s4 = 165
    for i in range(n_s4):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "LOCKED HELD-OUT TEST SET  /  VIEWS 100–105", "04 / 04")
        centered_text(draw, 88, "2,241 B vs Ground Truth", F_TITLE, WHITE)

        cell = 142
        pgap = 12
        lab_w = 112
        sx0 = (W - (lab_w + 6 * cell + 5 * pgap)) // 2
        sy0 = 196

        rows_info = [
            ("GT", WHITE, [Image.fromarray((np.clip(test_images[k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], [f"View {100+k}" for k in range(6)]),
            ("2,241 B", CYAN, [Image.fromarray((np.clip(m_res['preds'][k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], [f"{m_res['psnrs'][k]:.2f} dB" for k in range(6)]),
        ]
        for r_idx, (lbl, col, imgs_r, caps) in enumerate(rows_info):
            ry = sy0 + r_idx * (cell + 48)
            draw.text((sx0, ry + cell // 2 - 12), lbl, font=F_LABEL, fill=col)
            for k in range(6):
                px = sx0 + lab_w + k * (cell + pgap)
                draw.rounded_rectangle([px - 2, ry - 2, px + cell + 2, ry + cell + 2], radius=8, fill=(0, 0, 0), outline=col if r_idx else BORDER, width=1)
                img.paste(imgs_r[k].resize((cell, cell), Image.Resampling.NEAREST), (px, ry))
                bb = draw.textbbox((0, 0), caps[k], font=F_MONO_SM)
                draw.text((px + (cell - (bb[2] - bb[0])) / 2, ry + cell + 8), caps[k], font=F_MONO_SM, fill=col if r_idx else MUTED)

        # Stats summary pill row
        centered_text(draw, 594, f"Mean {m_res['psnr_mean']:.2f} dB   •   Min {m_res['psnr_min']:.2f} dB   •   Max {m_res['psnr_max']:.2f} dB", F_SUB, WHITE)

        # Size comparison card
        cy_bar = 668
        draw.rounded_rectangle([54, cy_bar, W - 54, cy_bar + 310], radius=18, fill=CARD, outline=BORDER, width=1)
        draw.text((84, cy_bar + 24), "TOTAL SIZE COMPARISON  (ENTIRE 3D NERF vs 1 SINGLE IMAGE)", font=F_SM_B, fill=WHITE)
        prog = ease_out(i / 45.0)
        bars = [
            ("hq_t28_l8  (2,241 B)", m_res["bytes"], CYAN, f"{raw_bytes/m_res['bytes']:.1f}x smaller"),
            ("hq_b24_2x3_s  (2,570 B)", c_res["bytes"], AMBER, f"{raw_bytes/c_res['bytes']:.1f}x smaller"),
            ("1 single test PNG  (7,977 B)", mean_png, PINK, "3.8x smaller"),
            ("1 raw 100x100x3  (30,000 B)", raw_bytes, RED, "baseline"),
        ]
        max_w = 500
        bx0 = 360
        for bi, (blab, bval, bcol, bnote) in enumerate(bars):
            by = cy_bar + 78 + bi * 54
            draw.text((84, by + 2), blab, font=F_SM_B if bi < 2 else F_SM, fill=bcol)
            bw = max(10, int(max_w * (bval / raw_bytes) * prog))
            draw.rounded_rectangle([bx0, by + 4, bx0 + max_w, by + 26], radius=6, fill=(24, 30, 44))
            draw.rounded_rectangle([bx0, by + 4, bx0 + bw, by + 26], radius=6, fill=bcol)
            draw.text((bx0 + max_w + 14, by + 2), bnote, font=F_SM_B if bi < 2 else F_SM, fill=bcol if bi < 2 else DIM)

        centered_text(draw, 1018, "smolNeRF  •  hq_t28_l8.py  •  2,241 B  •  23.11 dB  •  Pure Python + NumPy", F_MONO_SM, DIM)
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
