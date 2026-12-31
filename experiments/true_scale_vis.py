#!/usr/bin/env python3
"""Shared jaw-dropping visual primitives for smolNeRF Round 3 showcase videos.

- Full upper-hemisphere dome fly-around pre-renderer (AZ 0..360 deg, EL 12..64 deg)
- 100% TRUE LINEAR 2D area block (1 px^2 = 10.0 bytes, ZERO log scale!)
- Animated 5.5x linear magnifier lens with translucent projection beams & neon glow
- True linear horizontal bar comparison (100% = tiny_nerf 1.93 MB, ZERO log tricks!)
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1080

BG = (9, 12, 18)
CARD = (17, 22, 33)
BORDER = (40, 50, 70)
WHITE = (244, 245, 247)
MUTED = (160, 168, 182)
DIM = (108, 118, 134)

LIME = (163, 230, 53)
CYAN = (56, 189, 248)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)
PURPLE = (192, 132, 252)
PINK = (244, 114, 182)
RED = (248, 113, 113)
EMERALD = (52, 211, 153)

FULL_NERF_B = 4766752   # ECCV 2020 NeRF (coarse+fine 8x256 fp32, 1,191,688 params)
TINY_NERF_B = 1927184   # Original tiny_nerf (8x256 fp32, L=6, 481,796 params)
RAW_IMG_B = 30000       # 100x100x3 uint8
BYTES_PER_PX2 = 10.0    # 954 x 500 = 477,000 px^2 = 4.77 MB!

SANS = ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/SFNS.ttf"]
MONO = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New.ttf"]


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


F_HUGE = load_font(SANS, 92, index=1)
F_TITLE = load_font(SANS, 52, index=1)
F_TITLE_SM = load_font(SANS, 44, index=1)
F_SUB = load_font(SANS, 25, index=0)
F_LABEL = load_font(SANS, 21, index=1)
F_MED = load_font(SANS, 19, index=0)
F_SM = load_font(SANS, 16, index=0)
F_SM_B = load_font(SANS, 16, index=1)
F_XS = load_font(SANS, 14, index=0)
F_XS_B = load_font(SANS, 14, index=1)
F_MONO = load_font(MONO, 18, index=0)
F_MONO_SM = load_font(MONO, 15, index=0)
F_MONO_XS = load_font(MONO, 13, index=0)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 3 * t * t - 2 * t * t * t


def centered_text(draw: ImageDraw.ImageDraw, y: float, text: str, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    draw.text(((W - (bb[2] - bb[0])) / 2, y), text, font=font, fill=fill)


def draw_header(draw: ImageDraw.ImageDraw, kicker: str, page: str):
    draw.text((54, 34), kicker, font=F_MONO_SM, fill=DIM)
    bb = draw.textbbox((0, 0), page, font=F_MONO_SM)
    draw.text((W - 54 - (bb[2] - bb[0]), 34), page, font=F_MONO_SM, fill=DIM)
    draw.line([(54, 60), (W - 54, 60)], fill=BORDER, width=1)


def draw_dashed_rect(draw: ImageDraw.ImageDraw, xy, color, width=2, dash=8, gap=6):
    x0, y0, x1, y1 = xy
    for x in range(int(x0), int(x1), dash + gap):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
    for y in range(int(y0), int(y1), dash + gap):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)


def pre_render_dome(E_mod, fn, focal: float, n_frames: int = 90) -> list[tuple[Image.Image, float, float]]:
    """Render smooth full upper-hemisphere dome fly-around: AZ 0..360 deg, EL 12..64 deg."""
    radius = 4.0311284
    out_frames = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(n_frames):
            t = k / n_frames
            az = t * 360.0
            el = 38.0 + 26.0 * math.sin(2.0 * math.pi * t)
            pose = E_mod.pose_spherical(az, -el, radius)
            rgb = np.clip(np.asarray(fn(pose, float(focal)), dtype=np.float32), 0.0, 1.0)
            out_frames.append((Image.fromarray((rgb * 255.0).astype(np.uint8)), az, el))
    return out_frames


def render_true_scale_frame(
    frame_i: int,
    n_frames: int,
    page_str: str,
    kicker: str,
    mean_png: float,
    items: list[dict],
    highlight_single: bool = False,
) -> Image.Image:
    """Render ONE frame of the jaw-dropping TRUE LINEAR 2D AREA + 5.5x MAGNIFIER + LINEAR BAR scene.

    items: list of {"label": str, "bytes": int, "psnr": float, "col": tuple, "short": str}
           ordered from LARGEST to SMALLEST!
    """
    img = Image.new("RGBA", (W, H), (*BG, 255))
    draw = ImageDraw.Draw(img)
    draw_header(draw, kicker, page_str)

    centered_text(draw, 76, "True Linear Scale — Zero Log Tricks", F_TITLE_SM, WHITE)
    centered_text(draw, 130, "1 pixel^2 = 10.0 bytes  •  Every square area is 100% proportional to file size", F_MONO_SM, CYAN)

    # ---------------------------------------------------------
    # MASSIVE TRUE-AREA BLOCK: 954 x 500 px = 477,000 px^2 = 4.77 MB Full NeRF!
    # ---------------------------------------------------------
    x0, y0 = 63, 174
    fw, fh = 954, 500
    x1, y1 = x0 + fw, y0 + fh

    # Full NeRF block (4.77 MB)
    in_prog = ease_out(frame_i / 28.0)
    cur_fw = max(2, int(fw * in_prog))
    draw.rounded_rectangle([x0, y0, x0 + cur_fw, y1], radius=8, fill=(24, 17, 42, 255), outline=PURPLE, width=2)
    # Subtle 100 KB grid inside Full NeRF (100x100 px = 10,000 px^2 = 100 KB)
    if cur_fw > 40:
        for gx in range(x0 + 100, x0 + cur_fw, 100):
            draw.line([(gx, y0 + 2), (gx, y1 - 2)], fill=(42, 30, 68, 255), width=1)
        for gy in range(y0 + 100, y1, 100):
            draw.line([(x0 + 2, gy), (x0 + cur_fw - 2, gy)], fill=(42, 30, 68, 255), width=1)

    if in_prog > 0.7:
        draw.text((x0 + 408, y0 + 18), "FULL ECCV 2020 NeRF  (coarse + fine)", font=F_LABEL, fill=PURPLE)
        draw.text((x0 + 408, y0 + 46), "4,766,752 B  (4.77 MB)  •  1,191,688 fp32 params", font=F_MONO_SM, fill=(196, 170, 232, 255))
        draw.text((x0 + 408, y0 + 74), "each grid cell = 100 KB", font=F_MONO_XS, fill=(122, 98, 160, 255))

    # Original tiny_nerf block (1.93 MB = 40.4% exact area = 385 x 500 px!)
    tn_w = int(round((TINY_NERF_B / BYTES_PER_PX2) / fh))
    tn_prog = ease_out((frame_i - 8) / 28.0)
    cur_tw = max(0, int(tn_w * tn_prog))
    if cur_tw > 4:
        draw.rounded_rectangle([x0, y0, x0 + cur_tw, y1], radius=8, fill=(14, 34, 52, 235), outline=CYAN, width=2)
        if tn_prog > 0.7:
            draw.text((x0 + 18, y0 + 18), "Original tiny_nerf", font=F_LABEL, fill=CYAN)
            draw.text((x0 + 18, y0 + 46), "1,927,184 B  (1.93 MB)", font=F_MONO_SM, fill=(158, 218, 245, 255))
            draw.text((x0 + 18, y0 + 70), "8x256 fp32  •  481,796 params", font=F_MONO_XS, fill=(104, 158, 188, 255))

    # True-area nested squares anchored at bottom-left corner (x0, y1)
    raw_side = max(1, int(round(math.sqrt(RAW_IMG_B / BYTES_PER_PX2))))  # 55 px
    bx_s, by_s = x0 + 6, y1 - 6  # tiny 6 px inner margin so stroke isn't clipped by cyan border
    draw_dashed_rect(draw, [bx_s, by_s - raw_side, bx_s + raw_side, by_s], (*RED, 255), width=2, dash=6, gap=4)

    # Glow overlay for the tiny corner specks
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for it in items:
        s = max(2, int(round(math.sqrt(it["bytes"] / BYTES_PER_PX2))))
        gd.rectangle([bx_s - 2, by_s - s - 2, bx_s + s + 2, by_s + 2], fill=(*it["col"], 180))
        draw.rectangle([bx_s, by_s - s, bx_s + s, by_s], fill=(*it["col"], 255), outline=(255, 255, 255, 220) if s <= 12 else (*it["col"], 255), width=1)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=6))
    img = Image.alpha_composite(img, glow)
    draw = ImageDraw.Draw(img)

    # Pulsing reticle around the tiny 55x55 px corner
    pulse = 0.5 + 0.5 * math.sin(frame_i * 0.25)
    rp = int(10 + 12 * pulse)
    rx0, ry0 = bx_s - rp, by_s - raw_side - rp
    rx1, ry1 = bx_s + raw_side + rp, by_s + rp
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=8, outline=(*AMBER, int(110 + 140 * pulse)), width=2)

    # Pointer label pointing straight to the tiny speck!
    ptr_text = "ALL smolNeRFs + 1 raw img" if not highlight_single else f"{items[0]['short']} + 1 raw img"
    draw.text((bx_s + raw_side + 22, by_s - raw_side - 36), ptr_text, font=F_SM_B, fill=AMBER)
    draw.line([(bx_s + raw_side + 18, by_s - raw_side - 12), (bx_s + raw_side + 4, by_s - raw_side + 4)], fill=AMBER, width=2)

    # ---------------------------------------------------------
    # ANIMATED 5.5x LINEAR MAGNIFIER LENS (floating over right side of Full NeRF)
    # ---------------------------------------------------------
    zoom_p = ease_out((frame_i - 26) / 36.0)
    if zoom_p > 0.01:
        MAG = 5.5
        lens_s = 330
        lx0 = x1 - lens_s - 22
        ly0 = y1 - lens_s - 22
        lx1, ly1 = lx0 + lens_s, ly0 + lens_s

        # Interpolate lens position from corner out to right side
        cx0_l = int(bx_s + (lx0 - bx_s) * zoom_p)
        cy0_l = int((by_s - raw_side) + (ly0 - (by_s - raw_side)) * zoom_p)
        cl_s = max(raw_side, int(raw_side + (lens_s - raw_side) * zoom_p))
        cx1_l, cy1_l = cx0_l + cl_s, cy0_l + cl_s

        # Translucent projection beams connecting true corner -> lens
        beam = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        alpha_b = int(42 * zoom_p)
        bd.polygon([(bx_s + raw_side, by_s - raw_side), (cx0_l, cy0_l), (cx0_l, cy1_l), (bx_s + raw_side, by_s)], fill=(*CYAN, alpha_b))
        bd.line([(bx_s + raw_side, by_s - raw_side), (cx0_l, cy0_l)], fill=(*CYAN, int(190 * zoom_p)), width=2)
        bd.line([(bx_s + raw_side, by_s), (cx0_l, cy1_l)], fill=(*CYAN, int(190 * zoom_p)), width=2)
        img = Image.alpha_composite(img, beam)
        draw = ImageDraw.Draw(img)

        # Glass card background
        draw.rounded_rectangle([cx0_l, cy0_l, cx1_l, cy1_l], radius=14, fill=(10, 14, 24, 248), outline=CYAN, width=3)

        if zoom_p > 0.65:
            la = int(255 * min(1.0, (zoom_p - 0.65) / 0.35))
            # Title pill on top of lens
            pill_txt = "5.5x LINEAR ZOOM  (30.25x area)"
            bb = draw.textbbox((0, 0), pill_txt, font=F_XS_B)
            pw = bb[2] - bb[0] + 22
            draw.rounded_rectangle([cx0_l + 12, cy0_l - 14, cx0_l + 12 + pw, cy0_l + 12], radius=10, fill=(12, 34, 52, 255), outline=CYAN, width=1)
            draw.text((cx0_l + 23, cy0_l - 10), pill_txt, font=F_XS_B, fill=(*CYAN, la))

            # Anchor inside bottom-left of lens with clean padding
            ax_l, ay_l = cx0_l + 14, cy1_l - 14
            m_raw = int(round(MAG * math.sqrt(RAW_IMG_B / BYTES_PER_PX2)))  # 301 px!
            draw_dashed_rect(draw, [ax_l, ay_l - m_raw, ax_l + m_raw, ay_l], (*RED, la), width=2, dash=8, gap=5)
            draw.text((ax_l + 6, ay_l - m_raw + 4), "1 raw img (30 KB)", font=F_XS_B, fill=(*RED, la))

            # Also draw 1 PNG (7,977 B) dashed outline inside zoom
            m_png = int(round(MAG * math.sqrt(mean_png / BYTES_PER_PX2)))  # 155 px
            draw_dashed_rect(draw, [ax_l, ay_l - m_png, ax_l + m_png, ay_l], (*PINK, la), width=1, dash=5, gap=4)
            draw.text((ax_l + 6, ay_l - m_png - 18), f"1 PNG ({int(round(mean_png)):,} B)", font=F_XS, fill=(*PINK, la))

            # Draw every smolNeRF item inside lens (largest -> smallest)
            for idx_it, it in enumerate(items):
                ms = max(14, int(round(MAG * math.sqrt(it["bytes"] / BYTES_PER_PX2))))
                col = it["col"]
                # Slightly darker fill for big squares so smaller ones pop sharply
                fill_a = 105 if ms > 100 else 215
                sq_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                sd = ImageDraw.Draw(sq_layer)
                sd.rectangle([ax_l, ay_l - ms, ax_l + ms, ay_l], fill=(*col, int(fill_a * la / 255)), outline=(*col, la), width=2)
                img = Image.alpha_composite(img, sq_layer)
                draw = ImageDraw.Draw(img)

                # Smart non-overlapping labels inside or beside square
                lbl_s = f"{it['short']} ({it['psnr']:.2f} dB)"
                if ms >= 200:
                    draw.text((ax_l + 8, ay_l - ms + 6), lbl_s, font=F_XS_B, fill=(*WHITE, la))
                    draw.text((ax_l + 8, ay_l - ms + 24), f"{FULL_NERF_B/it['bytes']:,.0f}x < Full NeRF", font=F_XS, fill=(*col, la))
                elif ms >= 115:
                    draw.text((ax_l + 6, ay_l - ms + 6), it["short"], font=F_XS_B, fill=(*WHITE, la))
                    draw.text((ax_l + 6, ay_l - ms + 22), f"{it['psnr']:.2f} dB", font=F_XS, fill=(*col, la))
                else:
                    # Small < 1 KB speck: draw leader line to clean right-side callout inside the lens!
                    ty_off = ay_l - 34 - (len(items) - 1 - idx_it) * 26
                    lx_end = max(ax_l + ms + 12, cx0_l + 84)
                    if ty_off < cy0_l + 70:
                        ty_off = cy0_l + 70
                    short_note = f"{it['short']} · {it['psnr']:.2f} dB ({FULL_NERF_B/it['bytes']:,.0f}x)"
                    draw.line([(ax_l + ms + 2, ay_l - ms // 2), (lx_end - 4, ty_off + 8)], fill=(*col, la), width=1)
                    draw.text((lx_end, ty_off), short_note, font=F_XS_B, fill=(*col, la))

    # ---------------------------------------------------------
    # BOTTOM: TRUE LINEAR HORIZONTAL BAR (100% = tiny_nerf 1.93 MB!)
    # ---------------------------------------------------------
    cy_bar = 692
    ch_bar = 304
    draw.rounded_rectangle([54, cy_bar, W - 54, cy_bar + ch_bar], radius=16, fill=(*CARD, 255), outline=BORDER, width=1)
    draw.text((82, cy_bar + 16), "TRUE LINEAR BAR  (100% width = tiny_nerf 1.93 MB  •  NO LOG SCALE)", font=F_SM_B, fill=WHITE)

    bar_rows = [
        {"label": "tiny_nerf (1.93 MB)", "bytes": TINY_NERF_B, "col": CYAN, "note": "100% baseline (8x256 fp32)"},
    ]
    for it in items:
        pct = it["bytes"] / TINY_NERF_B * 100.0
        true_px = 450.0 * (it["bytes"] / TINY_NERF_B)
        if true_px < 1.0:
            note = f"{true_px:.2f} px ({TINY_NERF_B/it['bytes']:,.0f}x smaller!)"
        else:
            note = f"{pct:.2f}% ({TINY_NERF_B/it['bytes']:,.0f}x smaller!)"
        bar_rows.append({"label": f"{it['short']} ({it['psnr']:.2f} dB)", "bytes": it["bytes"], "col": it["col"], "note": note})

    max_rows = min(len(bar_rows), 5)
    bar_rows = bar_rows[:max_rows]
    bar_x0 = 296
    max_bw = 450
    row_step = 44 if max_rows == 5 else 52
    start_y = cy_bar + 54
    bar_prog = ease_out((frame_i - 10) / 40.0)

    for bi, br in enumerate(bar_rows):
        by = start_y + bi * row_step
        draw.text((82, by + 3), br["label"], font=F_SM_B if bi > 0 else F_SM, fill=br["col"])
        draw.rounded_rectangle([bar_x0, by + 4, bar_x0 + max_bw, by + 24], radius=4, fill=(24, 30, 44, 255))
        frac = br["bytes"] / TINY_NERF_B
        bw_true = max_bw * frac * bar_prog
        bw_draw = max(2, int(round(bw_true))) if bar_prog > 0.05 else 0
        if bw_draw > 0:
            draw.rounded_rectangle([bar_x0, by + 4, bar_x0 + bw_draw, by + 24], radius=4 if bw_draw >= 8 else 1, fill=br["col"])
            # Draw glowing tick arrow for microscopic sub-2px bars so viewer sees them!
            if bw_true < 6.0 and bar_prog > 0.5:
                draw.line([(bar_x0 + 1, by), (bar_x0 + 1, by + 28)], fill=(255, 255, 255, 220), width=2)
        draw.text((bar_x0 + max_bw + 14, by + 3), br["note"], font=F_XS_B if bi > 0 else F_XS, fill=br["col"] if bi > 0 else DIM)

    # Bottom footer inside card
    if len(items) == 1:
        b = items[0]["bytes"]
        ftxt = f"Full NeRF (4.77 MB) is {FULL_NERF_B/b:,.0f}x larger  •  Even 1 raw 100x100x3 image (30 KB) is {RAW_IMG_B/b:.1f}x larger"
    else:
        b_min = min(it["bytes"] for it in items)
        b_max = max(it["bytes"] for it in items)
        ftxt = f"Sub-pixel bars clamped to >=2 px so you can see them  •  True ratio vs Full NeRF: {FULL_NERF_B/b_max:,.0f}x to {FULL_NERF_B/b_min:,.0f}x!"
    centered_text(draw, cy_bar + ch_bar - 28, ftxt, F_MONO_XS, AMBER)

    return img.convert("RGB")
