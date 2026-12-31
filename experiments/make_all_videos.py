#!/usr/bin/env python3
"""Render dedicated 1080x1080 30fps H.264 showcase MP4s for every tier on the smolNeRF ladder."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import eval as E
import true_scale_vis as V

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
ROSE = (251, 113, 133)
ROSE_BG = (58, 22, 34)
PINK = (244, 114, 182)
RED = (248, 113, 113)

TINY_NERF_B = 1927184   # Original tiny_nerf (8x256 fp32, L=6, 481,796 params)
FULL_NERF_B = 4766752   # Full ECCV 2020 NeRF (coarse+fine 8x256 fp32, 1,191,688 params)

SPECS = [
    {
        "key": "463b",
        "sub": "r2_ultra_h7l9_27.py",
        "out": "smolnerf_463b.mp4",
        "tag": "ULTRA-SMOL EXTREME",
        "accent": LIME,
        "accent_bg": LIME_BG,
        "arch": "H=7, L=9 weight-tied SIREN  •  Hard X-mirror abs(x)  •  Direct-alpha zero-T",
        "detail": "116 B learned weights packed directly into printable ASCII via r_[*rb'...']/27-3",
    },
    {
        "key": "487b",
        "sub": "r2_ultra_h8l9_27.py",
        "out": "smolnerf_487b.mp4",
        "tag": ">= 20 dB CHAMPION",
        "accent": LIME,
        "accent_bg": LIME_BG,
        "arch": "H=8, L=9 weight-tied SIREN  •  Hard X-mirror abs(x)  •  Direct-alpha zero-T",
        "detail": "140 B learned weights + ASCII-byte coordinate-descent polish (0 extra bytes!)",
    },
    {
        "key": "605b",
        "sub": "r2_ultra_res24.py",
        "out": "smolnerf_605b_reservoir.mp4",
        "tag": "0-BYTE RESERVOIR Wh",
        "accent": PURPLE,
        "accent_bg": PURPLE_BG,
        "arch": "H=24, L=5 Reservoir SIREN  •  576-weight Wh = sin(arange**2)*.43 (0 bytes!)",
        "detail": "Only 216 learned bytes for input/output; entire 24x24 recurrent matrix is free",
    },
    {
        "key": "832b",
        "sub": "r2_hifi_h18l8_d40_pol.py",
        "out": "smolnerf_832b.mp4",
        "tag": ">= 22 dB CHAMPION",
        "accent": AMBER,
        "accent_bg": AMBER_BG,
        "arch": "H=18, L=8 weight-tied SIREN  •  Hard X-mirror abs(x)  •  Dual-exp zero-T",
        "detail": "486 B learned weights (/40-2) + sun shading *(1+c@[3,-2,6]/50) + byte polish",
    },
    {
        "key": "2241b",
        "sub": "hq_t28_l8.py",
        "out": "smolnerf_2241b.mp4",
        "tag": ">= 23 dB BRIDGE",
        "accent": CYAN,
        "accent_bg": CYAN_BG,
        "arch": "H=28, L=8 weight-tied SIREN  •  Soft X-sym [X,|X|]  •  49.5 px  •  N=64 slab",
        "detail": "426 B I/O @ 925-lvl + 56 B biases + 784 B shared 28x28 W looped 8x",
    },
    {
        "key": "2570b",
        "sub": "hq_b24_2x3_s.py",
        "out": "smolnerf_2570b.mp4",
        "tag": ">= 24 dB CHAMPION",
        "accent": CYAN,
        "accent_bg": CYAN_BG,
        "arch": "H=24 block-tied SIREN (2x3)  •  Soft X-sym [X,|X|]  •  49.5 px  •  N=64 slab",
        "detail": "Folded 1/rd scaling + 925-level I/O (3 B/2 w) + 95-level hidden (1 B/w)",
    },
    {
        "key": "3060b",
        "sub": "hq_b28_2x3_s.py",
        "out": "smolnerf_3060b.mp4",
        "tag": ">= 24.5 dB BRIDGE",
        "accent": CYAN,
        "accent_bg": CYAN_BG,
        "arch": "H=28 block-tied SIREN (2x3)  •  Soft X-sym [X,|X|]  •  49.5 px  •  N=64 slab",
        "detail": "Folded 1/rd scaling + 925-level I/O (3 B/2 w) + 95-level hidden (1 B/w)",
    },
    {
        "key": "7266b",
        "sub": "hq_u42_l3_s.py",
        "out": "smolnerf_7266b_subpng.mp4",
        "tag": "SUB-PNG (< 7,977 B)",
        "accent": AMBER,
        "accent_bg": AMBER_BG,
        "arch": "H=42 untied 3-layer SIREN  •  Soft X-sym [X,|X|]  •  49.5 px  •  N=64 slab",
        "detail": "Smaller than 1 single PNG! Float32 CPU render with red beacon & bucket teeth",
    },
    {
        "key": "24436b",
        "sub": "hq_g_u84.py",
        "out": "smolnerf_24436b_studio.mp4",
        "tag": "SUB-RAW STUDIO (< 30 KB)",
        "accent": ROSE,
        "accent_bg": ROSE_BG,
        "arch": "H=84 untied 3-layer SIREN  •  Signed (x,y,z) + view-dir  •  49.5 px  •  N=64",
        "detail": "Smaller than 1 raw 100x100x3 image! 9,025-level I/O + 95-level hidden",
    },
    {
        "key": "nosym_619b",
        "sub": "r3_nosym_20db.py",
        "out": "smolnerf_nosym_619b.mp4",
        "tag": "ZERO-SYM >= 20 dB",
        "accent": LIME,
        "accent_bg": LIME_BG,
        "arch": "H=13, L=8 tied SIREN (ReLU)  •  100% Zero Symmetry  •  49.5 px",
        "detail": "286 B learned weights + 3-pass ASCII polish (+0.87 dB for 0 extra bytes!)",
    },
    {
        "key": "nosym_964b",
        "sub": "r3_nosym_22db.py",
        "out": "smolnerf_nosym_964b.mp4",
        "tag": "ZERO-SYM >= 22 dB",
        "accent": CYAN,
        "accent_bg": CYAN_BG,
        "arch": "H=21, L=8 tied SIREN (ReLU)  •  100% Zero Symmetry  •  49.5 px",
        "detail": "630 B learned weights + 3-pass ASCII polish — beats hard-sym 832 B under 1 KB!",
    },
    {
        "key": "nosym_2591b",
        "sub": "r3_nosym_2500b.py",
        "out": "smolnerf_nosym_2591b.mp4",
        "tag": "ZERO-SYM FiLM-TIED",
        "accent": CYAN,
        "accent_bg": CYAN_BG,
        "arch": "H=27, L=6 FiLM-tied SIREN  •  Zero Sym + achrom view-dir  •  slab N=64",
        "detail": "Diagonal per-layer gating + dense teacher distillation from 30.7 dB teacher",
    },
    {
        "key": "nosym_7790b",
        "sub": "r3_nosym_subpng.py",
        "out": "smolnerf_nosym_7790b_subpng.mp4",
        "tag": "ZERO-SYM SUB-PNG (< 7,977 B)",
        "accent": AMBER,
        "accent_bg": AMBER_BG,
        "arch": "H=46 untied 3-layer SIREN  •  Zero Sym + view-dir  •  49^7 < 95^6 packing",
        "detail": "Smaller than 1 single PNG! 0.857 B/w mixed QAT + EMA beats old soft-sym +0.41 dB",
    },
    {
        "key": "nosym_24491b",
        "sub": "r3_nosym_studio.py",
        "out": "smolnerf_nosym_24491b_studio.mp4",
        "tag": "ZERO-SYM STUDIO (< 30 KB)",
        "accent": ROSE,
        "accent_bg": ROSE_BG,
        "arch": "H=90 untied 3-layer SIREN  •  Zero Sym + view-dir  •  49^7 < 95^6 packing",
        "detail": "0.857 B/w mixed QAT + EMA (0 dB Q-gap!)  •  2.5x faster than old 24.4 KB Studio",
    },
    {
        "key": "r6_997b",
        "sub": "r5_s1k_neus.py",
        "out": "smolnerf_r6_997b_neus.mp4",
        "tag": "ZERO-SYM SUB-1KB NEUS",
        "accent": CYAN,
        "accent_bg": CYAN_BG,
        "arch": "H=21, L=8 tied SIREN + back-to-front NeuS  •  100% Zero Symmetry",
        "detail": "630 B learned weights + 3-pass ASCII polish (+0.63 dB!)  •  v=tanh(a+1)+1",
    },
    {
        "key": "r6_2525b",
        "sub": "r6_hash_2500b.py",
        "out": "smolnerf_r6_2525b_hashed.mp4",
        "tag": "ZERO-SYM >= 24 dB HASHED",
        "accent": CYAN,
        "accent_bg": CYAN_BG,
        "arch": "H=40, L=3 HashedNet (K=1036) + NeuS + cam_gain  •  100% Zero Symmetry",
        "detail": "+1.28 dB over R3 at -66 B smaller!",
    },
    {
        "key": "r6_7875b",
        "sub": "r6_subpng.py",
        "out": "smolnerf_r6_7875b_subpng.mp4",
        "tag": "ZERO-SYM SUB-PNG (< 7,977 B)",
        "accent": AMBER,
        "accent_bg": AMBER_BG,
        "arch": "H=50, L=3 untied NeuS  •  portable rANS95 (-10.7%)  •  mixed-IO 9025/95",
        "detail": "Smaller than 1 single PNG (98.7%)  •  65k steps  •  back-to-front loop golf",
    },
    {
        "key": "r6_24505b",
        "sub": "r6_studio.py",
        "out": "smolnerf_r6_24505b_studio.mp4",
        "tag": "ZERO-SYM STUDIO (< 30 KB)",
        "accent": ROSE,
        "accent_bg": ROSE_BG,
        "arch": "H=85, L=4 untied NeuS  •  portable rANS95 (-12.7%)  •  mixed-IO 9025/95",
        "detail": "81.7% of 1 raw img  •  unconfounded L=4 depth win  •  70k steps (max 32.08 dB)",
    },
]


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

F_HUGE = load_font(SANS, 100, index=1)
F_TITLE = load_font(SANS, 54, index=1)
F_SUB = load_font(SANS, 26, index=0)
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


def find_payload_span(src: str) -> tuple[int, int]:
    if 'rb"""' in src:
        s = src.index('rb"""') + 5
        e = src.index('"""', s)
        return s, e
    if "rb'''" in src:
        s = src.index("rb'''") + 5
        e = src.index("'''", s)
        return s, e
    s = src.index('rb"') + 3
    e = src.index('"', s)
    return s, e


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


def render_one(spec: dict, test_images, test_poses, focal, raw_bytes, mean_png):
    path = ROOT / "submissions" / spec["sub"]
    out_mp4 = ROOT / "renders" / spec["out"]
    accent = spec["accent"]
    accent_bg = spec["accent_bg"]

    raw, src = E.audit_source(path)
    fn = E.load_renderer(src, path)
    res = E.evaluate_submission(path, test_images, test_poses, focal)
    s_idx, e_idx = find_payload_span(src)
    n_tot = len(raw)
    n_pay = e_idx - s_idx
    n_code = n_tot - n_pay
    print(f"[{spec['key']}] {path.name}: {n_tot:,} B ({n_code} code + {n_pay} weights) | {res['psnr_mean']:.2f} dB | {res['ms_mean']:.0f} ms/fr", flush=True)

    n_tt = 90
    dome = V.pre_render_dome(E, fn, focal, n_frames=n_tt)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def emit(img: Image.Image):
        proc.stdin.write(img.tobytes())

    # ---------------------------------------------------------
    # SCENE 1: Hero Title Card (0..3.0s = 90 fr)
    # ---------------------------------------------------------
    n_s1 = 90
    for i in range(n_s1):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, f"SMOLNERF  /  {path.stem.upper()}.PY  /  {spec['tag']}", "01 / 04")

        fr, az, el = dome[i % n_tt]
        fr_r = fr.resize((450, 450), Image.Resampling.BICUBIC)
        cx0, cy0 = (W - 450) // 2, 102
        draw.rounded_rectangle([cx0 - 6, cy0 - 6, cx0 + 456, cy0 + 456], radius=24, fill=(0, 0, 0), outline=accent, width=2)
        img.paste(fr_r, (cx0, cy0))
        hud = f"AZ {az:05.1f} deg  •  EL {el:04.1f} deg"
        hb = draw.textbbox((0, 0), hud, font=V.F_MONO_XS)
        hw = hb[2] - hb[0] + 22
        draw.rounded_rectangle([(W - hw) // 2, cy0 + 412, (W + hw) // 2, cy0 + 438], radius=12, fill=(10, 12, 18), outline=accent, width=1)
        draw.text(((W - (hb[2] - hb[0])) // 2, cy0 + 417), hud, font=V.F_MONO_XS, fill=WHITE)

        centered_text(draw, 582, "Pure NeRF in", F_SUB, MUTED)
        num_txt = f"{n_tot:,}"
        unit_txt = " bytes"
        nb = draw.textbbox((0, 0), num_txt, font=F_HUGE)
        ub = draw.textbbox((0, 0), unit_txt, font=F_TITLE)
        sx = (W - ((nb[2] - nb[0]) + (ub[2] - ub[0]))) / 2
        draw.text((sx, 612), num_txt, font=F_HUGE, fill=accent)
        draw.text((sx + (nb[2] - nb[0]), 652), unit_txt, font=F_TITLE, fill=WHITE)

        centered_text(draw, 742, f"{res['psnr_mean']:.2f} dB held-out PSNR.  Weights & raymarcher included.", F_SUB, WHITE)

        ratio_fn = f"{FULL_NERF_B/n_tot:,.0f}x < Full NeRF (4.77 MB)"
        ratio_img = f"{mean_png/n_tot:.1f}x < 1 PNG" if n_tot < mean_png else f"{raw_bytes/n_tot:.2f}x < 1 raw img"
        badges = [
            (ratio_fn, LIME, LIME_BG),
            (ratio_img, CYAN, CYAN_BG),
            (f"{res['ms_mean']:.0f} ms / frame", AMBER, AMBER_BG),
        ]
        widths = [draw.textbbox((0, 0), t, font=F_SM_B)[2] + 32 for t, _, _ in badges]
        bx = (W - (sum(widths) + 16 * (len(badges) - 1))) // 2
        for (t, fg, bg), bw in zip(badges, widths):
            pill(draw, bx, 822, t, F_SM_B, fg, bg)
            bx += bw + 16

        centered_text(draw, 914, spec["tag"], F_MED, accent)
        centered_text(draw, 968, "Printable ASCII only  •  Only numpy allowed  •  All 100 train views used", F_SM, DIM)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 2: TRUE LINEAR 2D AREA + 5.5x MAGNIFIER + LINEAR BAR (3.0..8.5s = 165 fr)
    # ---------------------------------------------------------
    n_s2 = 165
    short_s = f"{n_tot:,} B" if n_tot < 1000 else f"{n_tot/1000:.2f} KB"
    ts_item = [{"short": short_s, "bytes": n_tot, "psnr": res["psnr_mean"], "col": accent}]
    for i in range(n_s2):
        fr = V.render_true_scale_frame(
            frame_i=i,
            n_frames=n_s2,
            page_str="02 / 04",
            kicker=f"TRUE LINEAR SCALE  /  {path.stem.upper()}.PY  (NO LOG AXIS)",
            mean_png=mean_png,
            items=ts_item,
            highlight_single=True,
        )
        emit(fr)

    # ---------------------------------------------------------
    # SCENE 3: Large 580x580 Full-Hemisphere Dome Fly-Around (8.5..13.5s = 150 fr)
    # ---------------------------------------------------------
    n_s3 = 150
    card_s = 580
    cx0 = (W - card_s) // 2
    cy0 = 232
    for i in range(n_s3):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "FULL UPPER-HEMISPHERE DOME FLY-AROUND  /  NOVEL 3D VIEWS", "03 / 04")
        d_idx = int((i / n_s3) * n_tt) % n_tt
        fr_d, az_deg, el_deg = dome[d_idx]
        centered_text(draw, 92, "Full 3D Dome Fly-Around", F_TITLE, WHITE)
        centered_text(draw, 166, f"AZ {az_deg:05.1f} deg  •  EL {el_deg:04.1f} deg (12..64 deg)  •  Radius 4.03", F_MONO, CYAN)

        draw.rounded_rectangle([cx0 - 5, cy0 - 5, cx0 + card_s + 5, cy0 + card_s + 5], radius=22, fill=(0, 0, 0), outline=accent, width=3)
        img.paste(fr_d.resize((card_s, card_s), Image.Resampling.BICUBIC), (cx0, cy0))

        centered_text(draw, 852, f"{n_tot:,} B   •   {res['psnr_mean']:.2f} dB   •   {res['ms_mean']:.0f} ms/fr", F_SUB, WHITE)
        bx0, bx1, by = 120, W - 120, 916
        draw.rounded_rectangle([bx0, by, bx1, by + 12], radius=6, fill=(28, 35, 50))
        fx = int(bx0 + (bx1 - bx0) * ((i + 1) / n_s3))
        draw.rounded_rectangle([bx0, by, max(bx0 + 12, fx), by + 12], radius=6, fill=accent)
        centered_text(draw, 960, spec["arch"], F_SM, MUTED)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 4: All 6 Multi-Elevation Held-Out Views + Summary Card (13.5..17.5s = 120 fr)
    # ---------------------------------------------------------
    n_s4 = 120
    test_els = ["79 deg", "48 deg", "47 deg", "28 deg", "7 deg", "27 deg"]
    for i in range(n_s4):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw_header(draw, "LOCKED HELD-OUT TEST SET  /  MULTI-ELEVATION VIEWS 100-105", "04 / 04")
        centered_text(draw, 88, f"{n_tot:,} B vs Ground Truth", F_TITLE, WHITE)

        cell = 142
        pgap = 12
        lab_w = 112
        sx0 = (W - (lab_w + 6 * cell + 5 * pgap)) // 2
        sy0 = 212

        for k in range(6):
            px = sx0 + lab_w + k * (cell + pgap)
            hdr = f"V{100+k} ({test_els[k]})"
            hb = draw.textbbox((0, 0), hdr, font=V.F_MONO_XS)
            draw.text((px + (cell - (hb[2] - hb[0])) / 2, sy0 - 26), hdr, font=V.F_MONO_XS, fill=CYAN)

        rows_info = [
            ("GT", WHITE, [Image.fromarray((np.clip(test_images[k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], ["target"] * 6),
            (f"{short_s}", accent, [Image.fromarray((np.clip(res['preds'][k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], [f"{res['psnrs'][k]:.2f} dB" for k in range(6)]),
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

        centered_text(draw, 608, f"Mean {res['psnr_mean']:.2f} dB   •   Min {res['psnr_min']:.2f} dB   •   Max {res['psnr_max']:.2f} dB", F_SUB, WHITE)

        # Clean summary card (ZERO log bar, generous inner padding!)
        cy_bar = 668
        draw.rounded_rectangle([54, cy_bar, W - 54, cy_bar + 306], radius=18, fill=CARD, outline=BORDER, width=1)
        draw.text((86, cy_bar + 22), f"{spec['tag']}  •  TRUE COMPRESSION RATIOS", font=F_SM_B, fill=accent)

        tiles = [
            (f"{FULL_NERF_B/n_tot:,.0f}x", "smaller than", "Full NeRF (4.77 MB)", PURPLE),
            (f"{TINY_NERF_B/n_tot:,.0f}x", "smaller than", "tiny_nerf (1.93 MB)", CYAN),
            (f"{raw_bytes/n_tot:.1f}x", "smaller than", "1 raw img (30 KB)", RED),
            (f"{mean_png/n_tot:.2f}x", "vs 1 test PNG", f"({int(round(mean_png)):,} B)", PINK),
        ]
        tw_c = (W - 172 - 3 * 16) // 4
        for ti, (big, mid, sub, tc) in enumerate(tiles):
            tx = 86 + ti * (tw_c + 16)
            ty = cy_bar + 64
            draw.rounded_rectangle([tx, ty, tx + tw_c, ty + 132], radius=12, fill=(12, 16, 26), outline=tc, width=1)
            bb1 = draw.textbbox((0, 0), big, font=V.F_TITLE_SM)
            draw.text((tx + (tw_c - (bb1[2] - bb1[0])) / 2, ty + 18), big, font=V.F_TITLE_SM, fill=tc)
            bb2 = draw.textbbox((0, 0), mid, font=V.F_XS)
            draw.text((tx + (tw_c - (bb2[2] - bb2[0])) / 2, ty + 74), mid, font=V.F_XS, fill=MUTED)
            bb3 = draw.textbbox((0, 0), sub, font=V.F_XS_B)
            draw.text((tx + (tw_c - (bb3[2] - bb3[0])) / 2, ty + 96), sub, font=V.F_XS_B, fill=WHITE)

        draw.text((86, cy_bar + 220), spec["arch"], font=F_SM_B, fill=WHITE)
        draw.text((86, cy_bar + 252), f"{n_code:,} B code + {n_pay:,} B learned weights  •  {spec['detail']}", font=V.F_XS, fill=MUTED)

        centered_text(draw, 996, f"smolNeRF  •  {n_tot:,} B  •  100% self-contained printable ASCII Python + NumPy", F_MONO_SM, DIM)
        emit(img)

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed for {spec['out']} (rc={rc}):\n{stderr}")
    sz = out_mp4.stat().st_size / (1024 * 1024)
    print(f"  SAVED {out_mp4} ({sz:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="Subset of keys to render")
    args = ap.parse_args()
    test_images, test_poses, focal = E.load_test_data()
    raw_bytes, mean_png = E.single_image_refs(test_images)
    wanted = set(args.only) if args.only else {s["key"] for s in SPECS}
    for spec in SPECS:
        if spec["key"] in wanted:
            render_one(spec, test_images, test_poses, focal, raw_bytes, mean_png)


if __name__ == "__main__":
    main()
