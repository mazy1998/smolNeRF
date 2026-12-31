#!/usr/bin/env python3
"""Generate jaw-dropping 1080x1080 30fps H.264 showcase MP4 for Round 3 Zero-Symmetry smolNeRF.

ZERO log scales anywhere!
  Scene 1 (0..3.5s)  : Hero Reveal with full upper-hemisphere dome fly-around (31.10 dB Studio)
  Scene 2 (3.5..9.5s): TRUE LINEAR 2D AREA (1 px^2 = 10 B) + Animated 5.5x Magnifier Lens + Linear Bar
  Scene 3 (9.5..15.5s): Synchronized 2x2 Full-Hemisphere 3D Dome Fly-Around (AZ 0..360, EL 12..64)
  Scene 4 (15.5..19.5s): Held-Out Detail Comparison (Views 100 & 101 across all 4 tiers vs GT)
  Scene 5 (19.5..23.5s): All 6 Locked Multi-Elevation Held-Out Views (7 deg .. 79 deg) + Multiplier Summary
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import eval as E
import true_scale_vis as V

FPS = 30
TIERS = [
    ("619 B", "SUB-1KB (>=20 dB)", ROOT / "submissions" / "r3_nosym_20db.py", V.LIME),
    ("997 B", "SUB-1KB (>=22 dB)", ROOT / "submissions" / "r5_s1k_neus.py", V.CYAN),
    ("7.88 KB", "SUB-PNG (< 7,977 B)", ROOT / "submissions" / "r6_subpng.py", V.AMBER),
    ("24.5 KB", "STUDIO (< 30 KB)", ROOT / "submissions" / "r6_studio.py", V.ROSE),
]
OUT_MP4 = ROOT / "renders" / "smolnerf_hq_showcase.mp4"
TEST_ELS = ["79 deg", "48 deg", "47 deg", "28 deg", "7 deg", "27 deg"]


def main():
    print("Evaluating all 4 Round 3 zero-symmetry ladder tiers...")
    test_images, test_poses, focal = E.load_test_data()
    raw_bytes, mean_png = E.single_image_refs(test_images)

    loaded = []
    n_tt = 90
    for short, badge, path, col in TIERS:
        raw, src = E.audit_source(path)
        assert "abs(" not in src.lower(), f"abs() found in {path}!"
        fn = E.load_renderer(src, path)
        res = E.evaluate_submission(path, test_images, test_poses, focal)
        print(f"  {short:<8} {path.name:<28} {res['bytes']:>6,} B | {res['psnr_mean']:.2f} dB | {res['ms_mean']:.0f} ms/fr", flush=True)
        print(f"    pre-rendering {n_tt} dome fly-around frames...", flush=True)
        dome = V.pre_render_dome(E, fn, focal, n_frames=n_tt)
        loaded.append({"short": short, "badge": badge, "col": col, "res": res, "dome": dome})

    studio = loaded[3]

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{V.W}x{V.H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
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
        img = Image.new("RGB", (V.W, V.H), V.BG)
        draw = ImageDraw.Draw(img)
        V.draw_header(draw, "SMOLNERF  /  ROUND 6 ZERO-SYMMETRY FINALE", "01 / 05")

        fr, az, el = studio["dome"][i % n_tt]
        fr_r = fr.resize((450, 450), Image.Resampling.BICUBIC)
        cx0, cy0 = (V.W - 450) // 2, 92
        draw.rounded_rectangle([cx0 - 6, cy0 - 6, cx0 + 456, cy0 + 456], radius=24, fill=(0, 0, 0), outline=V.ROSE, width=3)
        img.paste(fr_r, (cx0, cy0))
        # Subtle live camera angle pill inside bottom of hero frame
        hud = f"AZ {az:05.1f} deg  •  EL {el:04.1f} deg"
        hb = draw.textbbox((0, 0), hud, font=V.F_MONO_XS)
        hw = hb[2] - hb[0] + 22
        draw.rounded_rectangle([(V.W - hw) // 2, cy0 + 412, (V.W + hw) // 2, cy0 + 438], radius=12, fill=(10, 12, 18), outline=V.ROSE, width=1)
        draw.text(((V.W - (hb[2] - hb[0])) // 2, cy0 + 417), hud, font=V.F_MONO_XS, fill=V.WHITE)

        V.centered_text(draw, 568, "100% ZERO SYMMETRY  •  PURE NUMPY  •  PRINTABLE ASCII", V.F_SM_B, V.EMERALD)
        V.centered_text(draw, 608, f"{loaded[0]['short']}  ->  {loaded[3]['short']}", V.F_TITLE, V.WHITE)
        V.centered_text(draw, 682, f"{loaded[0]['res']['psnr_mean']:.2f} dB  ->  {loaded[3]['res']['psnr_mean']:.2f} dB PSNR", V.F_TITLE, V.ROSE)
        V.centered_text(draw, 760, "No abs(x) mirroring.  No compression libraries.  All weights inside the script.", V.F_MED, V.MUTED)

        chips = [(f"{t['short']} · {t['res']['psnr_mean']:.2f} dB", t["col"]) for t in loaded]
        tw_tot = sum(draw.textbbox((0, 0), t, font=V.F_SM_B)[2] + 28 for t, _ in chips) + 14 * 3
        bx = (V.W - tw_tot) // 2
        for t, c in chips:
            bb = draw.textbbox((0, 0), t, font=V.F_SM_B)
            cw = bb[2] - bb[0] + 28
            draw.rounded_rectangle([bx, 834, bx + cw, 874], radius=20, fill=V.CARD, outline=c, width=1)
            draw.text((bx + 14, 845), t, font=V.F_SM_B, fill=c)
            bx += cw + 14

        V.centered_text(draw, 916, f"{V.FULL_NERF_B/studio['res']['bytes']:,.0f}x to {V.FULL_NERF_B/loaded[0]['res']['bytes']:,.0f}x smaller than Full ECCV 2020 NeRF (4.77 MB)", V.F_LABEL, V.AMBER)
        V.centered_text(draw, 956, f"{V.TINY_NERF_B/studio['res']['bytes']:,.0f}x to {V.TINY_NERF_B/loaded[0]['res']['bytes']:,.0f}x smaller than original tiny_nerf (1.93 MB)  •  No log scale!", V.F_MONO_SM, V.CYAN)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 2: TRUE LINEAR 2D AREA + 5.5x MAGNIFIER + LINEAR BAR (3.5..9.5s = 180 fr)
    # ---------------------------------------------------------
    n_s2 = 180
    # Ordered largest -> smallest so smaller squares sit visibly on top!
    ts_items = [
        {"short": loaded[k]["short"], "bytes": loaded[k]["res"]["bytes"], "psnr": loaded[k]["res"]["psnr_mean"], "col": loaded[k]["col"]}
        for k in (3, 2, 1, 0)
    ]
    for i in range(n_s2):
        fr = V.render_true_scale_frame(
            frame_i=i,
            n_frames=n_s2,
            page_str="02 / 05",
            kicker="TRUE-TO-SCALE SIZE COMPARISON  /  NO LOG AXIS",
            mean_png=mean_png,
            items=ts_items,
            highlight_single=False,
        )
        emit(fr)

    # ---------------------------------------------------------
    # SCENE 3: 2x2 Synchronized Full-Hemisphere Dome Fly-Around (9.5..15.5s = 180 fr)
    # ---------------------------------------------------------
    n_s3 = 180
    cs = 326
    gx_gap = 72
    gy_gap = 82
    lx = (V.W - (2 * cs + gx_gap)) // 2
    ty = 176

    for i in range(n_s3):
        img = Image.new("RGB", (V.W, V.H), V.BG)
        draw = ImageDraw.Draw(img)
        V.draw_header(draw, "FULL UPPER-HEMISPHERE DOME FLY-AROUND  /  4 ZERO-SYM TIERS", "03 / 05")

        d_idx = int((i / n_s3) * n_tt) % n_tt
        _, az_deg, el_deg = studio["dome"][d_idx]
        V.centered_text(draw, 80, "Same 3D Field, 40x Size Span", V.F_TITLE, V.WHITE)
        V.centered_text(draw, 142, f"AZ {az_deg:05.1f} deg  •  EL {el_deg:04.1f} deg (12..64 deg dome)  •  Pure NumPy CPU", V.F_MONO_SM, V.CYAN)

        for idx, tinfo in enumerate(loaded):
            cx = lx + (idx % 2) * (cs + gx_gap)
            cy = ty + (idx // 2) * (cs + gy_gap)
            col = tinfo["col"]
            res = tinfo["res"]
            draw.rounded_rectangle([cx - 3, cy - 3, cx + cs + 3, cy + cs + 3], radius=16, fill=(0, 0, 0), outline=col, width=2)
            img.paste(tinfo["dome"][d_idx][0].resize((cs, cs), Image.Resampling.BICUBIC), (cx, cy))
            pill_t = tinfo["badge"]
            bb = draw.textbbox((0, 0), pill_t, font=V.F_SM_B)
            pw = bb[2] - bb[0] + 18
            draw.rounded_rectangle([cx + 10, cy + 10, cx + 10 + pw, cy + 36], radius=10, fill=(10, 12, 18), outline=col, width=1)
            draw.text((cx + 19, cy + 15), pill_t, font=V.F_SM_B, fill=col)

            cap = f"{res['bytes']:,} B  •  {res['psnr_mean']:.2f} dB  •  {res['ms_mean']:.0f} ms/fr"
            bb2 = draw.textbbox((0, 0), cap, font=V.F_LABEL)
            draw.text((cx + (cs - (bb2[2] - bb2[0])) / 2, cy + cs + 14), cap, font=V.F_LABEL, fill=V.WHITE)
            ratio = f"{V.FULL_NERF_B/res['bytes']:,.0f}x < Full NeRF  ({V.TINY_NERF_B/res['bytes']:,.0f}x < tiny_nerf)"
            bb3 = draw.textbbox((0, 0), ratio, font=V.F_XS_B)
            draw.text((cx + (cs - (bb3[2] - bb3[0])) / 2, cy + cs + 44), ratio, font=V.F_XS_B, fill=col)

        bx0, bx1, by = 92, V.W - 92, 994
        draw.rounded_rectangle([bx0, by, bx1, by + 10], radius=5, fill=(28, 35, 50))
        fx = int(bx0 + (bx1 - bx0) * ((i + 1) / n_s3))
        draw.rounded_rectangle([bx0, by, max(bx0 + 10, fx), by + 10], radius=5, fill=V.ROSE)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 4: Zoomed Side-by-Side Detail (Views 100 & 101) (15.5..19.5s = 120 fr)
    # ---------------------------------------------------------
    n_s4 = 120
    for i in range(n_s4):
        img = Image.new("RGB", (V.W, V.H), V.BG)
        draw = ImageDraw.Draw(img)
        V.draw_header(draw, "HELD-OUT DETAIL COMPARISON  /  VIEWS 100 & 101", "04 / 05")
        V.centered_text(draw, 82, "Every Brick & Tooth, Zero Symmetry", V.F_TITLE_SM, V.WHITE)

        cols_data = [(t["short"], t["res"], t["col"]) for t in loaded] + [("Ground Truth", None, V.WHITE)]
        cw = 186
        cgap = 16
        sx0 = (V.W - (5 * cw + 4 * cgap)) // 2

        for vi, (v_idx, v_label) in enumerate([(0, "HELD-OUT VIEW 100  (79 deg overhead)"), (1, "HELD-OUT VIEW 101  (48 deg mid-angle)")]):
            ry = 196 + vi * 334
            draw.text((sx0, ry - 30), v_label, font=V.F_SM_B, fill=V.MUTED)
            for ci, (lbl, r_obj, col) in enumerate(cols_data):
                px = sx0 + ci * (cw + cgap)
                if r_obj is None:
                    im_src = Image.fromarray((np.clip(test_images[v_idx], 0, 1) * 255).astype(np.uint8))
                    sub = "target"
                else:
                    im_src = Image.fromarray((np.clip(r_obj["preds"][v_idx], 0, 1) * 255).astype(np.uint8))
                    sub = f"{r_obj['psnrs'][v_idx]:.2f} dB"
                draw.rounded_rectangle([px - 2, ry - 2, px + cw + 2, ry + cw + 2], radius=10, fill=(0, 0, 0), outline=col, width=2 if ci >= 3 else 1)
                img.paste(im_src.resize((cw, cw), Image.Resampling.NEAREST), (px, ry))
                bb1 = draw.textbbox((0, 0), lbl, font=V.F_LABEL)
                draw.text((px + (cw - (bb1[2] - bb1[0])) / 2, ry + cw + 12), lbl, font=V.F_LABEL, fill=col)
                bb2 = draw.textbbox((0, 0), sub, font=V.F_MONO_SM)
                draw.text((px + (cw - (bb2[2] - bb2[0])) / 2, ry + cw + 40), sub, font=V.F_MONO_SM, fill=V.WHITE if r_obj else V.MUTED)

        draw.rounded_rectangle([54, 860, V.W - 54, 996], radius=16, fill=V.CARD, outline=V.BORDER, width=1)
        V.centered_text(draw, 880, "ROUND 6 BREAKTHROUGHS  (100% ZERO-SYMMETRY PURE NERF)", V.F_SM_B, V.EMERALD)
        V.centered_text(draw, 914, "NeuS SDF head  •  portable base-95 rANS95 (-12.7%)  •  L=4 depth", V.F_MONO_SM, V.WHITE)
        V.centered_text(draw, 948, "Mixed-IO 9025/95  •  back-to-front loop golf  •  ASCII byte polish", V.F_MONO_SM, V.ROSE)
        emit(img)

    # ---------------------------------------------------------
    # SCENE 5: All 6 Locked Held-Out Multi-Elevation Views (19.5..23.5s = 120 fr)
    # ---------------------------------------------------------
    n_s5 = 120
    for i in range(n_s5):
        img = Image.new("RGB", (V.W, V.H), V.BG)
        draw = ImageDraw.Draw(img)
        V.draw_header(draw, "LOCKED HELD-OUT TEST SET  /  MULTI-ELEVATION VIEWS 100-105", "05 / 05")
        V.centered_text(draw, 82, "All 6 Elevations (7 deg to 79 deg)", V.F_TITLE_SM, V.WHITE)

        cell = 142
        pgap = 12
        lab_w = 112
        sx0 = (V.W - (lab_w + 6 * cell + 5 * pgap)) // 2
        sy0 = 186

        # Column elevation headers
        for k in range(6):
            px = sx0 + lab_w + k * (cell + pgap)
            hdr = f"V{100+k} ({TEST_ELS[k]})"
            hb = draw.textbbox((0, 0), hdr, font=V.F_MONO_XS)
            draw.text((px + (cell - (hb[2] - hb[0])) / 2, sy0 - 26), hdr, font=V.F_MONO_XS, fill=V.CYAN)

        rows_info = [
            ("GT", V.WHITE, [Image.fromarray((np.clip(test_images[k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], ["target"] * 6),
            (studio["short"], V.ROSE, [Image.fromarray((np.clip(studio['res']['preds'][k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], [f"{studio['res']['psnrs'][k]:.2f} dB" for k in range(6)]),
            (loaded[2]["short"], V.AMBER, [Image.fromarray((np.clip(loaded[2]['res']['preds'][k], 0, 1) * 255).astype(np.uint8)) for k in range(6)], [f"{loaded[2]['res']['psnrs'][k]:.2f} dB" for k in range(6)]),
        ]
        for r_idx, (lbl, col, imgs_r, caps) in enumerate(rows_info):
            ry = sy0 + r_idx * (cell + 38)
            draw.text((sx0, ry + cell // 2 - 12), lbl, font=V.F_LABEL, fill=col)
            for k in range(6):
                px = sx0 + lab_w + k * (cell + pgap)
                draw.rounded_rectangle([px - 2, ry - 2, px + cell + 2, ry + cell + 2], radius=8, fill=(0, 0, 0), outline=col if r_idx > 0 else V.BORDER, width=1)
                img.paste(imgs_r[k].resize((cell, cell), Image.Resampling.NEAREST), (px, ry))
                bb = draw.textbbox((0, 0), caps[k], font=V.F_MONO_SM)
                draw.text((px + (cell - (bb[2] - bb[0])) / 2, ry + cell + 7), caps[k], font=V.F_MONO_SM, fill=col if r_idx > 0 else V.MUTED)

        # Clean 4-tile summary strip (NO log bar!)
        sy_card = 744
        gap_c = 16
        cw_c = (V.W - 108 - 3 * gap_c) // 4
        for idx, tinfo in enumerate(loaded):
            cx = 54 + idx * (cw_c + gap_c)
            b = tinfo["res"]["bytes"]
            col = tinfo["col"]
            draw.rounded_rectangle([cx, sy_card, cx + cw_c, sy_card + 228], radius=16, fill=V.CARD, outline=col, width=2)
            V_t = tinfo["short"]
            bb1 = draw.textbbox((0, 0), V_t, font=V.F_TITLE_SM)
            draw.text((cx + (cw_c - (bb1[2] - bb1[0])) / 2, sy_card + 20), V_t, font=V.F_TITLE_SM, fill=col)
            p_t = f"{tinfo['res']['psnr_mean']:.2f} dB"
            bb2 = draw.textbbox((0, 0), p_t, font=V.F_SUB)
            draw.text((cx + (cw_c - (bb2[2] - bb2[0])) / 2, sy_card + 76), p_t, font=V.F_SUB, fill=V.WHITE)
            m1 = f"{V.TINY_NERF_B/b:,.0f}x < tiny_nerf"
            bb3 = draw.textbbox((0, 0), m1, font=V.F_SM_B)
            draw.text((cx + (cw_c - (bb3[2] - bb3[0])) / 2, sy_card + 124), m1, font=V.F_SM_B, fill=V.CYAN)
            m2 = f"{V.FULL_NERF_B/b:,.0f}x < Full NeRF"
            bb4 = draw.textbbox((0, 0), m2, font=V.F_SM_B)
            draw.text((cx + (cw_c - (bb4[2] - bb4[0])) / 2, sy_card + 154), m2, font=V.F_SM_B, fill=V.PURPLE)
            sp = f"{tinfo['res']['ms_mean']:.0f} ms/frame"
            bb5 = draw.textbbox((0, 0), sp, font=V.F_MONO_XS)
            draw.text((cx + (cw_c - (bb5[2] - bb5[0])) / 2, sy_card + 190), sp, font=V.F_MONO_XS, fill=V.MUTED)

        V.centered_text(draw, 994, "All 100 upper-hemisphere train views used  •  100% Zero Symmetry  •  NumPy only", V.F_MONO_SM, V.DIM)
        emit(img)

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{stderr}")
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Saved {OUT_MP4} ({size_mb:.2f} MB, {n_s1+n_s2+n_s3+n_s4+n_s5} frames @ {FPS} fps)")


if __name__ == "__main__":
    main()
