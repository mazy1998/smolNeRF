#!/usr/bin/env python3
"""smolNeRF editorial film v2: 9 beats, digestible pacing, 121.0 s @ 30 fps (1080x1080).

Built from user feedback + Claude Opus (w1:p18) art-direction critique:
- Beat 1: Hero opening (r6_studio.py: 24.5 KB, 31.59 dB, 100x100, dB note)
- Beat 2: Inside 619 B — code -> 22x13 weight-space morph + live render
- Beat 3: Every non-weight line of 619 B explained (8 stages) + REAL 13-tile 8x loop activations
- Beat 4: Bridge — 5 exact token swaps from 619 B (looped) to 24.5 KB (4 untied layers)
- Beat 5: What changed — row-by-row diff: Full NeRF (4.77 MB) vs Tiny NeRF (1.93 MB) vs smolNeRF
- Beat 6: Rendering 3D, slice by slice — live NeuS L=4 sweep + crosshair + ray physics
- Beat 7: Best model vs Ground Truth — 400x400 (exact 4x) curtain wipe + |GT-ours|x10 error map
- Beat 8: Inside 24.5 KB — real 49-bin histogram + bits/weight compression cascade
- Beat 9: Exact true linear scale (1 px^2 = 10 B, fh=500) + End card

    /opt/anaconda3/bin/python experiments/make_editorial_v2.py --cache /tmp/smolnerf_v2_cache
    ... --stills DIR --frames 120,300,...
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import math
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import eval as E  # noqa: E402

W = H = 1080
FPS = 30
XF = 18  # 0.6s smooth black dissolve
OUT = ROOT / "renders" / "smolnerf_editorial.mp4"
SUB = ROOT / "submissions"

# Semantic palette (one color, one meaning)
BLACK = (0, 0, 0)
WHITE = (245, 245, 247)
MUTED = (138, 146, 162)
DIM = (82, 90, 106)
INK = (206, 211, 220)
PANEL = (12, 14, 19)
BORDER = (38, 44, 58)
CYAN = (92, 225, 230)    # Python code / rays
LIME = (180, 245, 83)    # Weights / activations / loop
VIOLET = (185, 131, 255) # Full NeRF (4.77 MB)
GOLD = (255, 202, 58)    # Tiny NeRF (1.93 MB) / prior curve
CORAL = (255, 93, 115)   # smolNeRF best model (24.5 KB)

FULL_NERF_B = 4766752  # ECCV 2020 NeRF, coarse + fine, raw fp32 weights alone
TINY_NERF_B = 1927184  # official tiny_nerf, 8x256, raw fp32 weights alone
RAW_IMG_B = 30000      # 100x100x3 uint8
B_PER_PX2 = 10.0
M = 68

SANS = "/System/Library/Fonts/HelveticaNeue.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"
FACE = {"r": (SANS, 0), "b": (SANS, 1), "l": (SANS, 7), "m": (SANS, 10), "mono": (MONO, 0), "monob": (MONO, 1)}
_fonts: dict = {}


def F(kind: str, size: float) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _fonts:
        path, idx = FACE[kind]
        _fonts[key] = ImageFont.truetype(path, size=size, index=idx)
    return _fonts[key]


# ----------------------------------------------------------------- helpers
def clamp(t: float) -> float:
    return 0.0 if t < 0 else 1.0 if t > 1 else t


def ramp(i: float, start: float, dur: float) -> float:
    return clamp((i - start) / max(dur, 1e-6))


def ease_out(t: float) -> float:
    return 1.0 - (1.0 - clamp(t)) ** 3


def ease_io(t: float) -> float:
    t = clamp(t)
    return t * t * (3 - 2 * t)


def reveal(i: float, start: float, dur: float = 18, rise: float = 12):
    p = ease_out(ramp(i, start, dur))
    return p, (1 - p) * rise


def dim(c, a: float):
    a = clamp(a)
    return tuple(int(round(v * a)) for v in c)


def mix(c0, c1, t: float):
    t = clamp(t)
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1))


def canvas() -> Image.Image:
    return Image.new("RGB", (W, H), BLACK)


def text(d, xy, s, font, col, a: float = 1.0, anchor: str = "ls"):
    if a > 0.004:
        d.text(xy, s, font=font, fill=dim(col, a), anchor=anchor)


def runs(d, x, y, parts, a: float = 1.0, align: str = "l"):
    total = sum(f.getlength(s) for s, f, _ in parts)
    cx = x - total / 2 if align == "c" else x - total if align == "r" else x
    for s, f, c in parts:
        text(d, (cx, y), s, f, c, a)
        cx += f.getlength(s)
    return total


def aa_shape(img, pts, col, a: float = 1.0, width: float = 0, closed: bool = True):
    if a <= 0.004:
        return
    S = 4
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = int(width) + 3
    x0, y0 = int(math.floor(min(xs))) - pad, int(math.floor(min(ys))) - pad
    x1, y1 = int(math.ceil(max(xs))) + pad, int(math.ceil(max(ys))) + pad
    m = Image.new("L", ((x1 - x0) * S, (y1 - y0) * S), 0)
    md = ImageDraw.Draw(m)
    P = [((x - x0) * S, (y - y0) * S) for x, y in pts]
    if width:
        md.line(P + ([P[0]] if closed else []), fill=255, width=max(1, int(round(width * S))), joint="curve")
    else:
        md.polygon(P, fill=255)
    m = m.resize((x1 - x0, y1 - y0), Image.Resampling.BOX)
    if a < 1:
        m = m.point(lambda v: int(v * a))
    img.paste(tuple(col), (x0, y0), m)


def aa_line(img, p0, p1, col, a: float = 1.0, width: float = 1.5):
    aa_shape(img, [p0, p1], col, a, width=width, closed=False)


def aa_arc(img, cx, cy, r, a0_deg, a1_deg, col, a: float = 1.0, width: float = 2.0, steps: int = 64):
    pts = []
    for k in range(steps + 1):
        ang = math.radians(a0_deg + (a1_deg - a0_deg) * k / steps)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    aa_shape(img, pts, col, a, width=width, closed=False)


def aa_circle(img, cx, cy, r, col, a: float = 1.0, width: float = 0):
    aa_arc(img, cx, cy, r, 0, 360, col, a, width=width, steps=48)


def arrow_h(img, x0, y, x1, col, a: float = 1.0, width: float = 2.2, head: float = 8):
    aa_line(img, (x0, y), (x1, y), col, a, width)
    sgn = 1 if x1 >= x0 else -1
    aa_shape(img, [(x1 - sgn * head, y - head * 0.7), (x1, y), (x1 - sgn * head, y + head * 0.7)], col, a, width=width, closed=False)


def dashed_rect(d, box, col, dash: int = 6, gap: int = 4, width: int = 1):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    for x in range(x0, x1, dash + gap):
        d.line([(x, y0), (min(x + dash, x1), y0)], fill=col, width=width)
        d.line([(x, y1), (min(x + dash, x1), y1)], fill=col, width=width)
    for y in range(y0, y1, dash + gap):
        d.line([(x0, y), (x0, min(y + dash, y1))], fill=col, width=width)
        d.line([(x1, y), (x1, min(y + dash, y1))], fill=col, width=width)


def put(img, arr, x, y, size, a: float = 1.0, nearest: bool = False):
    if a <= 0.004:
        return
    im = arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
    im = im.resize((size, size), Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    if a < 1:
        im = im.point(lambda v: int(v * a))
    box = (int(x), int(y), int(x) + size, int(y) + size)
    img.paste(ImageChops.lighter(img.crop(box), im), box)


def header(d, beat_n: int, title: str, subtitle: str, a: float = 1.0):
    text(d, (M, 52), "smolNeRF  \u00b7  Round 6", F("mono", 14), DIM, a)
    text(d, (W - M, 52), f"{beat_n} / 9", F("mono", 14), DIM, a, "rs")
    text(d, (M, 122), title, F("b", 50), WHITE, a)
    text(d, (M, 160), subtitle, F("r", 21), MUTED, a)


def fade(img, a: float):
    return img if a >= 1 else img.point(lambda v: int(v * clamp(a)))


def dissolve(img_a, img_b, t: float):
    return ImageChops.add(fade(img_a, 1 - ease_io((t + 0.5) / (XF * 0.55))), fade(img_b, ease_io((t - XF * 0.42) / (XF * 0.55))))


def hb(n: float) -> str:
    if n < 1000:
        return f"{int(n)} B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} MB"
    return f"{n / 1000:.2f} KB" if n < 10000 else f"{n / 1000:.1f} KB"


def math_mask(tex: str, em_px: float) -> Image.Image:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(10, 2), dpi=300)
    fig.text(0.5, 0.5, f"${tex}$", fontsize=em_px * 72 / 300, color="white", ha="center", va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return Image.open(buf).convert("RGBA").getchannel("A")


def put_mask(img, mask, x, y, col, a: float = 1.0):
    if a <= 0.004:
        return
    m = mask if a >= 1 else mask.point(lambda v: int(v * a))
    img.paste(tuple(col), (int(x), int(y)), m)


# ------------------------------------------------------------------- data
TIER_FILES = [
    ("r3_nosym_20db.py", LIME),       # 619 B, 20.85 dB
    ("r5_s1k_neus.py", CYAN),         # 997 B, 22.40 dB
    ("r6_hash_2500b.py", VIOLET),     # 2,525 B, 24.28 dB
    ("r6_subpng.py", GOLD),           # 7,875 B, 28.66 dB
    ("r6_studio.py", CORAL),          # 24,505 B, 31.59 dB (BEST)
]
T: dict[str, dict] = {}
G: dict = {}


def load_dome_fast(t: dict, n: int, cache: Path | None):
    f = cache / f"dome_{t['name']}_{n}.npz" if cache else None
    if f and f.exists():
        z = np.load(f)
        rgb, az, el = z["rgb"], z["az"], z["el"]
    else:
        radius = 4.0311284
        fn, focal = t["fn"], float(G["focal"])

        def _one(k: int):
            tt = k / n
            az_d = tt * 360.0
            el_d = 38.0 + 26.0 * math.sin(2.0 * math.pi * tt)
            pose = E.pose_spherical(az_d, -el_d, radius)
            im = np.clip(np.asarray(fn(pose, focal), dtype=np.float32), 0.0, 1.0)
            return (im * 255.0).astype(np.uint8), az_d, el_d

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(_one, range(n)))
        rgb = np.stack([r[0] for r in rows])
        az = np.array([r[1] for r in rows])
        el = np.array([r[2] for r in rows])
        if f:
            np.savez_compressed(f, rgb=rgb, az=az, el=el)
    e = np.clip((np.minimum(np.arange(100), 99 - np.arange(100)) + 0.5) / 8, 0, 1)
    e = e * e * (3 - 2 * e)
    return (rgb * (e[:, None] * e[None, :])[None, :, :, None]).astype(np.uint8), az, el


def studio_samples(ns, p, f, beta_half: float):
    D, b, I, Wt, B = ns["D"], ns["b"], ns["I"], ns["W"], ns["B"]
    L, n_h = Wt.shape[0], Wt.shape[1]
    *R, c = p.astype("f")[:3].T
    d = np.c_[D / f, D[:, :1] * 0 - 1] @ R
    tbox = (b[:, None] - c) / d
    n = tbox.min(0).max(-1).clip(2.3, 5.8)
    e = tbox.max(0).min(-1).clip(n, 5.8)
    m = e > n
    d, n, e = d[m], n[m], e[m]
    s = (e - n) / 64.0
    t = n[:, None] + (np.arange(64, dtype="f") + 0.5) * s[:, None]
    V0 = (d / np.linalg.norm(d, 2, -1, True)) @ B[L + 3 : L + 6]
    W0 = I[: 3 * n_h].reshape(3, n_h)
    b0 = I[3 * n_h : 4 * n_h]
    ws = I[4 * n_h : 5 * n_h]
    bs = I[5 * n_h]
    wr = B[L : L + 3].T
    br = I[5 * n_h + 1 : 5 * n_h + 4]
    v_list, rgb_list = [], []
    for k in range(64):
        X = c + d * t[:, k : k + 1]
        g = np.sin(X @ W0 + b0)
        h = g
        for li in range(L):
            h = np.sin(h @ Wt[li] + B[li] + (g if li else 0) + (V0 if li == L - 1 else 0))
        v_list.append(np.tanh(beta_half * (h @ ws + bs)) + np.float32(1.00002))
        rgb_list.append(np.float32(1.0) / (np.float32(1.0) + np.exp(-(h @ wr + br))))
    v_all = np.stack(v_list, axis=1)
    rgb_all = np.stack(rgb_list, axis=1)
    v_next = np.c_[v_all[:, 1:], np.full((len(v_all), 1), 2.00002, dtype="f")]
    alpha = np.float32(1.0) - np.minimum(np.float32(1.0), v_next / v_all)
    return m, t, s, alpha, rgb_all


def compute_loop_tiles(Q: np.ndarray, res: int = 44):
    """Evaluate the REAL 619 B network on a vertical x-z slice (y=0) through the Lego dozer,
    capturing the 13 hidden activations after each of the 8 weight-tied passes."""
    xs = np.linspace(-1.1, 1.1, res, dtype=np.float32)
    zs = np.linspace(1.1, -1.1, res, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    pts = np.stack([gx, np.zeros_like(gx), gz], axis=-1).reshape(-1, 3)
    g = np.sin(pts @ Q[5:8] * 3.0 + Q[4])
    h = g.copy()
    passes = []
    for _ in range(8):
        h = np.sin(h @ Q[9:] + Q[8] + g)
        # Map [-1, 1] -> [0, 1] RGB (cyan negative, black 0, lime positive)
        pos = np.clip(h, 0.0, 1.0)[..., None] * np.array(LIME, dtype=np.float32)
        neg = np.clip(-h, 0.0, 1.0)[..., None] * np.array(CYAN, dtype=np.float32)
        rgb = np.clip(pos + neg, 0, 255).astype(np.uint8).reshape(res, res, 13, 3)
        passes.append(rgb.transpose(2, 0, 1, 3))  # (13, res, res, 3)
    # Also compute density slice after pass 8 so viewer sees the Lego silhouette emerge
    return passes


def compute_619_ray_strip(Q: np.ndarray, focal: float, pose: np.ndarray):
    """Compute real accumulated color o along the center ray of the 619 B model."""
    *R, c = pose[:3].T.astype(np.float32)
    d = np.array([0.0, 0.0, -1.0], dtype=np.float32) @ R
    ts = np.linspace(5.3, 2.8, 32, dtype=np.float32)
    o = np.zeros(3, dtype=np.float32)
    strip = []
    for t in ts:
        h = g = np.sin((c + d * t) @ Q[5:8] * 3.0 + Q[4])
        for _ in range(8):
            h = np.sin(h @ Q[9:] + Q[8] + g)
        a, *b = (h @ Q[:4].T).T
        e = float(np.exp(-max(float(a), 0.0) / 4.0))
        rgb = 1.0 / (1.0 + np.exp(np.array(b, dtype=np.float32)))
        o = o * e + (1.0 - e) * rgb
        strip.append(np.clip(o, 0.0, 1.0).copy())
    return np.stack(strip)  # (32, 3)


def prepare(cache: Path | None):
    imgs, poses, focal = E.load_test_data()
    _, mean_png = E.single_image_refs(imgs)
    G.update(focal=focal, gt=imgs, poses=poses, mean_png=mean_png)
    for fname, col in TIER_FILES:
        path = SUB / fname
        raw, src = E.audit_source(path)
        t0 = time.perf_counter()
        fn = E.load_renderer(src, path)
        load_ms = (time.perf_counter() - t0) * 1000.0
        res = E.evaluate_submission(path, imgs, poses, focal)
        weights = sum(len(a or b or c) for a, b, c in re.findall(r'rb"""(.*?)"""|rb\'\'\'(.*?)\'\'\'|rb"(.*?)"', src, re.S))
        rec = dict(
            name=path.stem, file=fname, col=col, src=src, fn=fn, bytes=len(raw),
            weights=weights, code=len(raw) - weights, psnr=res["psnr_mean"],
            pmin=res["psnr_min"], pmax=res["psnr_max"], psnrs=res["psnrs"],
            preds=res["preds"], hb=hb(len(raw)), load_ms=load_ms,
        )
        T[fname] = rec
        print(f"  {fname:20s}: {len(raw):6,d} B ({len(raw)-weights:,d} code + {weights:,d} w) | {res['psnr_mean']:.2f} dB | load {load_ms:.0f} ms", flush=True)

    print("pre-rendering domes (619 B & 24.5 KB) ...", flush=True)
    G["dome_studio"] = load_dome_fast(T["r6_studio.py"], 180, cache)
    G["dome_619"] = load_dome_fast(T["r3_nosym_20db.py"], 120, cache)

    # Beat 2 & 3: real 619 B weights, loop activation tiles, and center-ray accumulation strip
    src619 = T["r3_nosym_20db.py"]["src"]
    m = re.search(r'rb"(.*?)"', src619, re.S)
    G["w0"], G["w1"] = m.start(1), m.end(1)
    G["Q"] = np.frombuffer(m.group(1).encode("ascii"), "B").reshape(22, 13) / 40 - 2
    G["loop_tiles"] = compute_loop_tiles(G["Q"].astype(np.float32), res=44)
    G["ray_strip_619"] = compute_619_ray_strip(G["Q"].astype(np.float32), float(focal), poses[1])

    # Beat 8: REAL live counts from r6_studio.py (zero hardcoded guesses!)
    ns_s = T["r6_studio.py"]["fn"].__globals__
    src_s = T["r6_studio.py"]["src"]
    S_arr = np.asarray(ns_s["S"], dtype=np.int64)
    F_arr = np.asarray(ns_s["F"], dtype=np.float64)
    G["hist_emp"] = np.bincount(S_arr, minlength=49).astype(np.float64) / len(S_arr)
    G["hist_cdf"] = F_arr / F_arr.sum()
    G["n_hid"] = int(np.asarray(ns_s["W"]).size)
    G["n_io"] = int(np.asarray(ns_s["I"]).size + np.asarray(ns_s["B"]).size)
    G["n_tot"] = G["n_hid"] + G["n_io"]
    G["fp32_bytes"] = G["n_tot"] * 4
    G["raw_b95_hid"] = int(math.ceil(G["n_hid"] * math.log(49) / math.log(95)))
    m_off = re.search(r"s=a\[(\d+):\]", src_s)
    assert m_off, "Could not parse I/O byte offset from r6_studio.py"
    G["studio_io_b"] = int(m_off.group(1))
    G["studio_hid_b"] = T["r6_studio.py"]["weights"] - G["studio_io_b"]
    mb_tau = re.search(r"/([0-9.]+)\)\*\*2", src_s)
    assert mb_tau, "Could not parse Gaussian tau from r6_studio.py"
    G["studio_tau"] = mb_tau.group(1)
    G["rans_saving_pct"] = (1.0 - G["studio_hid_b"] / G["raw_b95_hid"]) * 100.0
    print(f"  r6_studio stats: n_hid={G['n_hid']:,}, n_io={G['n_io']:,}, n_tot={G['n_tot']:,}, "
          f"fp32={G['fp32_bytes']:,} B, raw_b95_hid={G['raw_b95_hid']:,} B, "
          f"hid_b={G['studio_hid_b']:,} B (-{G['rans_saving_pct']:.1f}%), tau={G['studio_tau']}", flush=True)

    # Exact elevations for test views (single source of truth!)
    G["elevs"] = [
        math.degrees(math.asin(float(p[2, 3]) / float(np.linalg.norm(p[:3, 3]))))
        for p in poses
    ]

    # Beat 6: live NeuS L=4 slice-by-slice render & exact parity check
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pose = E.pose_spherical(42.0, -32.0, 4.0311284)
        mb = re.search(r"tanh\(([0-9.eE+-]+)\*", src_s)
        assert mb, "Could not find beta_half in r6_studio.py"
        G["march"] = studio_samples(ns_s, pose, np.float32(focal), float(mb.group(1)))
        mask, t_m, _, alpha, rgb = G["march"]
        full = np.zeros((10000, 3), "f")
        wts = -np.diff(np.cumprod(1.0 - alpha, -1), 1, -1, 1)
        full[mask] = (wts[:, :, None] * rgb).sum(1)
        ref = np.asarray(T["r6_studio.py"]["fn"](pose, float(focal)), "f").reshape(-1, 3)
    err = float(np.abs(full - ref).max())
    assert err < 1e-3, f"Beat 6 raymarch mismatch: {err}"
    print(f"  Beat 6 NeuS L=4 parity OK: max_err={err:.6f}", flush=True)

    # Pick a crisp foreground pixel near center and save its (px, py) for the render crosshair!
    hit_map = np.zeros(10000, dtype=np.int32) - 1
    hit_map[mask] = np.arange(len(t_m))
    best_ri, best_peak, best_px, best_py = 0, -1.0, 50, 50
    for py in range(44, 58):
        for px in range(44, 58):
            ri = hit_map[py * 100 + px]
            if ri >= 0:
                pk = float(wts[ri].max())
                if pk > best_peak:
                    best_peak, best_ri, best_px, best_py = pk, ri, px, py
    G["ray_px"], G["ray_py"] = best_px, best_py
    G["ray_t"] = t_m[best_ri]
    G["ray_w"] = wts[best_ri]
    G["ray_T"] = np.cumprod(1.0 - alpha[best_ri])

    # Pre-render compact LaTeX equations (sized comfortably inside 446px right column!)
    G["eq"] = [
        math_mask(r"\mathbf{x}_i = \mathbf{o} + t_i\,\mathbf{d}", 34),
        math_mask(r"\mathbf{h} \leftarrow \sin(\mathbf{h}W + \mathbf{b} + \mathbf{g})", 33),
        math_mask(r"\Phi(s)=\sigma(\beta s),\;\alpha_i=\max\!\left(0,1-\frac{\Phi_{i+1}}{\Phi_i}\right)", 25),
        math_mask(r"C(\mathbf{r}) = \sum_{i=1}^{64} T_i\,\alpha_i\,\mathbf{c}_i", 34),
    ]


# ------------------------------------------------------------------ Beat 1: Hero Opening (7.0 s)
def beat1(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    rgb, _, _ = G["dome_studio"]
    put(img, rgb[i % len(rgb)], (W - 550) // 2, 58, 550)
    text(d, (M, 52), "smolNeRF  \u00b7  Round 6", F("mono", 14), DIM)
    text(d, (W - M, 52), "1 / 9", F("mono", 14), DIM, 1.0, "rs")
    p, dy = reveal(j, 12)
    text(d, (W / 2, 668 + dy), "A full 3D NeRF in", F("r", 34), MUTED, p, "ms")
    p, dy = reveal(j, 24)
    st = T["r6_studio.py"]
    runs(d, W / 2, 788 + dy, [(st["hb"], F("b", 118), CORAL), ("   \u00b7   ", F("l", 56), DIM), (f"{st['psnr']:.2f} dB", F("l", 76), WHITE)], p, "c")
    p, dy = reveal(j, 42)
    text(d, (W / 2, 858 + dy), "Entire Python file: code, decoder, raymarcher & weights.", F("r", 28), WHITE, p, "ms")
    p, dy = reveal(j, 58)
    text(d, (W / 2, 904 + dy), "Trained at 100\u00d7100 (100 views)  \u00b7  no mirroring  \u00b7  pure NumPy", F("mono", 18), MUTED, p, "ms")
    p, _ = reveal(j, 76)
    text(d, (W / 2, 944), "dB measures image accuracy (higher is sharper)", F("r", 18), DIM, p, "ms")
    p, _ = reveal(j, 96)
    t619 = T["r3_nosym_20db.py"]
    runs(d, W / 2, 996, [("Smallest working version: ", F("mono", 16), DIM), (t619["hb"], F("monob", 16), LIME),
                          (f" ({t619['psnr']:.2f} dB)", F("mono", 16), DIM)], p, "c")
    return img


# ------------------------------------------------------------------ Beat 2: Inside 619 B Morph (11.0 s)
COLS, ROWS, CW, CH = 29, 22, 31, 34
GX0, GY0 = (W - COLS * CW) // 2, 224
HC, HX0, HY0 = 25, 224, 298
HEAT_GROUPS = [(0, 4, "output x4", "density + RGB"), (4, 5, "bias", ""), (5, 8, "input x3", "x, y, z"),
               (8, 9, "bias", ""), (9, 22, "hidden 13x13", "looped 8x")]


def heat_col(v: float):
    a = min(abs(v) / 1.15, 1.0)
    return dim(LIME if v > 0 else CYAN, 0.08 + 0.92 * a**1.35)


def beat2(i):
    j = max(i, 0)
    t0 = T["r3_nosym_20db.py"]
    img = canvas()
    d = ImageDraw.Draw(img)
    text(d, (M, 52), "smolNeRF  \u00b7  Round 6", F("mono", 14), DIM)
    text(d, (W - M, 52), "2 / 9", F("mono", 14), DIM, 1.0, "rs")
    text(d, (M, 122), f"How a 3D NeRF packs into {t0['bytes']} bytes", F("b", 46), WHITE)
    x = M
    for col, n, label in [(CYAN, t0["code"], " of Python code"), (LIME, t0["weights"], " of learned weights")]:
        d.rectangle([x, 150, x + 12, 162], fill=col)
        x += 22
        x += runs(d, x, 164, [(f"{n} B", F("b", 21), col), (label, F("r", 21), MUTED)]) + 38

    src, w0, w1 = t0["src"], G["w0"], G["w1"]
    shown = int(len(src) * ease_out(ramp(j, 0, 38)))
    tint = ramp(j, 28, 22)
    head = (w1 - w0) * ramp(j, 48, 56)
    out = 1 - ramp(j, 136, 18)
    fm = F("mono", 27)
    glow = Image.new("RGB", (W, H), BLACK)
    gd = ImageDraw.Draw(glow)
    Q = G["Q"]
    for k, ch in enumerate(src[:shown]):
        gx = GX0 + (k % COLS) * CW + CW / 2
        gy = GY0 + (k // COLS) * CH + 25
        if w0 <= k < w1:
            r = k - w0
            lit = clamp(head - r)
            col = mix(INK, LIME, lit)
            if 0 < head - r < 7:
                col = mix(col, WHITE, 1 - (head - r) / 7)
            fly = ease_io(ramp(j, 144 + 26 * r / (w1 - w0), 34))
            if fly <= 0:
                text(d, (gx, gy), ch, fm, col, 1, "ms")
                if lit > 0:
                    text(gd, (gx, gy), ch, fm, LIME, lit * out, "ms")
            else:
                hy, hx = divmod(r, 13)
                tx = HX0 + hx * HC + HC / 2
                ty = HY0 + hy * HC + HC / 2
                px = gx + (tx - gx) * fly
                py = (gy - 9) + (ty - (gy - 9)) * fly
                text(d, (px, py + 9), ch, fm, LIME, (1 - fly) ** 2, "ms")
                s = 4 + 7 * fly
                d.rectangle([px - s, py - s, px + s, py + s], fill=dim(heat_col(Q[hy, hx]), fly**2))
        else:
            if ch == "\n":
                text(d, (gx, gy), "\u21b5", fm, DIM, out, "ms")
            elif ch == " ":
                text(d, (gx, gy), "\u00b7", fm, DIM, 0.8 * out, "ms")
            else:
                text(d, (gx, gy), ch, fm, mix(INK, CYAN, tint), out, "ms")
    if j < 156:
        img = ImageChops.add(img, glow.filter(ImageFilter.GaussianBlur(7)).point(lambda v: int(v * 0.6)))
        d = ImageDraw.Draw(img)
    text(d, (M, 998), f"submissions/{t0['file']}  \u00b7  smallest complete example (10 lines, no mirroring)", F("mono", 16), DIM, out)

    a = ramp(j, 180, 18)
    if a > 0:
        text(d, (HX0, HY0 - 18), 'r_[*rb"..."].reshape(22,13)/40-2', F("mono", 16), MUTED, a)
        for r0, r1, l1, l2 in HEAT_GROUPS:
            ya, yb = HY0 + r0 * HC + 2, HY0 + r1 * HC - 3
            d.line([(HX0 - 12, ya), (HX0 - 12, yb)], fill=dim(DIM, a))
            ym = (ya + yb) / 2
            if l2:
                text(d, (HX0 - 22, ym - 3), l1, F("mono", 15), MUTED, a, "rs")
                text(d, (HX0 - 22, ym + 16), l2, F("mono", 14), DIM, a, "rs")
            else:
                text(d, (HX0 - 22, ym + 5), l1, F("mono", 15), MUTED, a, "rs")
        rgb, _, _ = G["dome_619"]
        put(img, rgb[i % len(rgb)], 640, HY0 + 275 - 178, 356, a)
        arrow_h(img, HX0 + 13 * HC + 22, HY0 + 275, HX0 + 13 * HC + 78, MUTED, ramp(j, 188, 12))
    p, dy = reveal(j, 198)
    if p > 0:
        f1, f2 = F("b", 28), F("r", 28)
        parts = [(f"{t0['weights']} ASCII bytes", f1, LIME), ("        ", f2, WHITE), ("9-layer 3D neural field", f2, WHITE),
                 (f"  ({t0['psnr']:.2f} dB)", f2, MUTED)]
        total = sum(f.getlength(s) for s, f, _ in parts)
        x0 = W / 2 - total / 2
        runs(d, x0, 938 + dy, parts, p)
        ax = x0 + f1.getlength(parts[0][0])
        arrow_h(img, ax + 16, 928 + dy, ax + f2.getlength(parts[1][0]) - 16, WHITE, p, 2.2, 8)
    return img


# ------------------------------------------------------------------ Beat 3: Line-by-Line + Real 8x Loop Tiles (30.0 s)
CODE_DISPLAY = [
    ("01", "from numpy import*", 0),
    ("02", "y,x=mgrid[-50:50,-50:50]+.5", 0),
    ("03", 'q=r_[*rb"...286 weights..."].reshape(22,13)/40-2', 1),
    ("04", "def r(p,f):", 2),
    ("05", " *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0", 2),
    ("06", " for t in r_[5.3:2.8:32j]:", 3),
    ("07", "  h=g=sin((c+d*t)@q[5:8]*3+q[4])", 4),
    ("08", "  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)", 5),
    ("09", "  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))", 6),
    ("10", " return o.T*(1+c@[.035,-.042,.13])", 7),
]
# 8 generous stages totaling 900 frames (30.0 s)!
STAGE_WINDOWS = [
    (0, 90),     # 3.0 s — lines 1-2 setup
    (90, 180),   # 3.0 s — line 3 decode
    (180, 290),  # 3.7 s — lines 4-5 rays
    (290, 395),  # 3.5 s — line 6 march
    (395, 500),  # 3.5 s — line 7 encode
    (500, 700),  # 6.7 s — line 8 WEIGHT-TIED 8x LOOP (25 fr / pass!)
    (700, 800),  # 3.3 s — line 9a density & opacity
    (800, 900),  # 3.3 s — lines 9b-10 blend & shade
]
STAGE_INFO = [
    ("Lines 1\u20132  \u00b7  Setup", "Pure NumPy & a 100\u00d7100 grid",
     "Pixel centers span \u221249.5 to +49.5 around the middle ray.", CYAN),
    ("Line 3  \u00b7  Unpack weights", "One ASCII character becomes one number",
     "Character code divided by 40 minus 2 fills a 22\u00d713 table.", LIME),
    ("Lines 4\u20135  \u00b7  Camera rays", "Turn every pixel into a 3D ray",
     "Unpacks rotation R and position c to shoot 10,000 rays.", CYAN),
    ("Line 6  \u00b7  Depth march", "Step along each ray, far to near",
     "32 evenly spaced depths from t = 5.3 back toward the camera.", GOLD),
    ("Line 7  \u00b7  3D input layer", "Turn each 3D point into 13 sine waves",
     "Saves the result as g so every loop pass can re-read it.", LIME),
    ("Line 8  \u00b7  Weight-tied looping", "Same 13\u00d713 matrix, run 8 times",
     "Eight layers of depth for the byte cost of one single matrix.", LIME),
    ("Line 9a  \u00b7  Outputs & opacity", "Read density and color from h",
     "Positive density a turns into how much light passes: e = exp(\u2212a/4).", CORAL),
    ("Lines 9b\u201310  \u00b7  Blend & shade", "Stack all 32 depths into a pixel",
     "Near slices cover far ones; three floats add directional sunlight.", CORAL),
]


def draw_stage_graphic(img, d, st_idx: int, local_t: float, accent):
    cx, cy = W / 2, 796
    if st_idx == 0:
        gs = 176
        gx0, gy0 = cx - gs / 2 - 120, cy - gs / 2
        d.rectangle([gx0, gy0, gx0 + gs, gy0 + gs], fill=PANEL, outline=dim(CYAN, 0.75))
        for k in range(1, 10):
            p = k * gs / 10
            d.line([(gx0 + p, gy0), (gx0 + p, gy0 + gs)], fill=dim(CYAN, 0.18))
            d.line([(gx0, gy0 + p), (gx0 + gs, gy0 + p)], fill=dim(CYAN, 0.18))
        aa_circle(img, gx0 + gs / 2, cy, 7 + 3 * math.sin(local_t * 5), LIME, 1.0, 2.0)
        d = ImageDraw.Draw(img)
        text(d, (gx0, gy0 - 12), "\u221249.5", F("mono", 16), MUTED)
        text(d, (gx0 + gs, gy0 - 12), "+49.5", F("mono", 16), MUTED, 1, "rs")
        text(d, (gx0 + gs + 38, cy - 18), "100 \u00d7 100 = 10,000 rays", F("b", 22), WHITE)
        text(d, (gx0 + gs + 38, cy + 16), "centers from \u221249.5 to +49.5", F("mono", 17), CYAN)
    elif st_idx == 1:
        # Real ASCII character -> weight number mini morph
        chars = list(T["r3_nosym_20db.py"]["src"][G["w0"] : G["w0"] + 6])
        for k, ch in enumerate(chars):
            bx = cx - 320 + k * 112
            val = ord(ch) / 40.0 - 2.0
            a = ramp(local_t, k * 0.08, 0.25)
            d.rounded_rectangle([bx, cy - 64, bx + 84, cy - 8], radius=8, fill=PANEL, outline=dim(LIME, a), width=1)
            text(d, (bx + 42, cy - 28), ch, F("monob", 26), LIME, a, "ms")
            d.line([(bx + 42, cy - 4), (bx + 42, cy + 20)], fill=dim(MUTED, a), width=2)
            d.rounded_rectangle([bx, cy + 24, bx + 84, cy + 72], radius=8, fill=dim(heat_col(val), a), outline=dim(BORDER, a))
            text(d, (bx + 42, cy + 54), f"{val:+.2f}", F("monob", 18), WHITE, a, "ms")
        text(d, (cx, cy + 106), "ascii code \u00f7 40 \u2212 2  fills the 22\u00d713 table", F("mono", 17), MUTED, 1, "ms")
    elif st_idx == 2:
        ox, oy = cx - 260, cy
        px = cx - 20
        d.rectangle([px - 5, oy - 82, px + 5, oy + 82], fill=dim(CYAN, 0.3), outline=CYAN)
        aa_circle(img, ox, oy, 11, WHITE, 1.0, 0)
        for ry in np.linspace(-68, 68, 7):
            p = clamp(local_t * 1.35 - abs(ry) / 340)
            ex = ox + (cx + 260 - ox) * p
            ey = oy + ry * 1.75 * p
            aa_line(img, (ox, oy), (ex, ey), CYAN, 0.78, 2.0)
            aa_circle(img, ex, ey, 3.5, WHITE, p, 0)
        d = ImageDraw.Draw(img)
        text(d, (ox, oy + 36), "camera c", F("mono", 16), MUTED, 1, "ms")
        text(d, (px, oy + 110), "100\u00d7100 grid", F("mono", 16), CYAN, 1, "ms")
        text(d, (cx + 185, oy + 110), "d = ray @ R", F("mono", 16), MUTED, 1, "ms")
    elif st_idx == 3:
        x_near, x_far = cx - 240, cx + 260
        d.line([(x_near, cy), (x_far, cy)], fill=DIM, width=2)
        aa_circle(img, x_near - 46, cy, 10, WHITE, 1.0, 0)
        text(d, (x_near - 46, cy + 34), "cam", F("mono", 16), MUTED, 1, "ms")
        prog = ease_io(local_t)
        cur_k = int(prog * 31)
        for k in range(32):
            sx = x_far - (x_far - x_near) * k / 31.0
            active = k <= cur_k
            h_tick = 24 if (k == cur_k) else (12 if active else 7)
            d.line([(sx, cy - h_tick), (sx, cy + h_tick)], fill=GOLD if active else DIM, width=3 if k == cur_k else 2)
        cur_x = x_far - (x_far - x_near) * prog
        cur_t = 5.3 - 2.5 * prog
        aa_circle(img, cur_x, cy, 9, GOLD, 1.0, 0)
        d = ImageDraw.Draw(img)
        text(d, (cur_x, cy - 38), f"t = {cur_t:.2f}  ({cur_k+1} / 32)", F("mono", 18), GOLD, 1, "ms")
        text(d, (x_near, cy + 38), "near 2.8", F("mono", 16), MUTED, 1, "ms")
        text(d, (x_far, cy + 38), "far 5.3 (start)", F("mono", 16), MUTED, 1, "ms")
    elif st_idx == 4:
        text(d, (cx - 290, cy + 6), "(x, y, z)", F("monob", 24), WHITE, 1, "ms")
        arrow_h(img, cx - 205, cy, cx - 120, LIME, 1.0, 2.4)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([cx - 112, cy - 38, cx + 38, cy + 38], radius=10, fill=PANEL, outline=LIME, width=2)
        text(d, (cx - 37, cy + 8), "q[5:8]", F("monob", 21), LIME, 1, "ms")
        arrow_h(img, cx + 46, cy, cx + 106, LIME, 1.0, 2.4)
        pts = [(cx + 116 + k * 2.8, cy - math.sin(k * 0.23 + local_t * 5.0) * 34) for k in range(76)]
        aa_shape(img, pts, LIME, 1.0, 3.0, closed=False)
        d = ImageDraw.Draw(img)
        text(d, (cx + 224, cy + 62), "g = 13 sine waves (saved)", F("mono", 16), LIME, 1, "ms")
    elif st_idx == 5:
        # SIGNATURE: 8x WEIGHT-TIED LOOPING ORBIT + REAL 13 FEATURE TILES FROM G["Q"]!
        pass_f = local_t * 8.0
        pass_n = min(8, int(pass_f) + 1)
        ang = (pass_f % 1.0) * 2.0 * math.pi - math.pi / 2
        ox, oy, R_orb = cx - 256, cy - 28, 76
        aa_circle(img, ox, oy, R_orb, dim(LIME, 0.26), 1.0, 2.5)
        aa_arc(img, ox, oy, R_orb + 13, -90, -90 + 360.0 * clamp(pass_f / 8.0), LIME, 0.95, 3.5, steps=96)
        ms = 70
        mx0, my0 = ox - ms / 2, oy - ms / 2
        pulse = 0.55 + 0.45 * math.sin(pass_f * 2 * math.pi)
        d.rectangle([mx0, my0, mx0 + ms, my0 + ms], fill=PANEL, outline=mix(LIME, WHITE, pulse * 0.5), width=2)
        text(d, (ox, oy - 6), "q[9:]", F("monob", 17), LIME, 1, "ms")
        text(d, (ox, oy + 14), "13\u00d713", F("mono", 13), MUTED, 1, "ms")
        px = ox + R_orb * math.cos(ang)
        py = oy + R_orb * math.sin(ang)
        aa_circle(img, px, py, 9, LIME, 0.35, 0)
        aa_circle(img, px, py, 5.0, WHITE, 1.0, 0)
        d = ImageDraw.Draw(img)
        text(d, (ox, oy + R_orb + 36), f"pass {pass_n} of 8", F("monob", 20), LIME, 1, "ms")
        for k in range(8):
            aa_circle(img, ox - 63 + k * 18, oy + R_orb + 56, 4.2, LIME if k < pass_n else DIM, 1.0, 0)
        arrow_h(img, ox + R_orb + 22, oy, ox + R_orb + 58, MUTED, 0.9, 2.0)

        # Right side: ALL 13 REAL feature maps h[0..12] on a vertical slice through the Lego!
        tiles = G["loop_tiles"][pass_n - 1]
        ts, tgap = 64, 8
        tx0 = cx - 68
        ty0 = cy - 86
        text(d, (tx0, ty0 - 16), f"Live activations h after pass {pass_n}  (vertical slice through Lego)", F("mono", 14), MUTED)
        for ch in range(13):
            row, col = (0, ch) if ch < 7 else (1, ch - 7)
            tx = int(round(tx0 + col * (ts + tgap)))
            ty = int(round(ty0 + row * (ts + tgap)))
            im_t = Image.fromarray(tiles[ch]).resize((ts, ts), Image.Resampling.BILINEAR)
            img.paste(im_t, (tx, ty))
            d.rectangle([tx, ty, tx + ts, ty + ts], outline=dim(BORDER, 0.9))
        # Last empty slot shows "+g" label!
        tx, ty = int(round(tx0 + 6 * (ts + tgap))), int(round(ty0 + (ts + tgap)))
        d.rectangle([tx, ty, tx + ts, ty + ts], fill=PANEL, outline=dim(LIME, 0.45))
        text(d, (tx + ts / 2, ty + ts / 2 - 4), "+ g", F("monob", 18), LIME, 1, "ms")
        text(d, (tx + ts / 2, ty + ts / 2 + 16), "each pass", F("mono", 11), DIM, 1, "ms")
        text(d, (tx0 + 3.5 * (ts + tgap) - tgap / 2, ty0 + 2 * ts + tgap + 38),
             "169 B stored once   \u00b7   1,352 virtual weights executed", F("mono", 15), WHITE, 1, "ms")
    elif st_idx == 6:
        # Density a -> transparency e = exp(-a/4)
        vals = [0.0, 2.0, 6.0, 12.0]
        for k, a_val in enumerate(vals):
            e_val = math.exp(-a_val / 4.0)
            bx = cx - 320 + k * 175
            bh = 110 * e_val
            d.rectangle([bx, cy - 55, bx + 110, cy + 55], fill=PANEL, outline=BORDER)
            d.rectangle([bx + 8, cy + 55 - bh, bx + 102, cy + 55], fill=dim(CORAL, 0.85))
            text(d, (bx + 55, cy - 68), f"a = {a_val:.0f}", F("mono", 17), MUTED, 1, "ms")
            text(d, (bx + 55, cy + 82), f"e = {e_val:.2f}", F("monob", 18), WHITE, 1, "ms")
        text(d, (cx, cy + 116), "higher density a  means less background shows through", F("mono", 16), MUTED, 1, "ms")
    else:
        # REAL accumulated center-ray color strip from G["ray_strip_619"]!
        strip = G["ray_strip_619"]
        sw, sh = 720, 74
        sx0, sy0 = cx - sw / 2, cy - 30
        prog = ease_io(clamp(local_t * 1.15))
        n_vis = max(1, int(round(prog * 32)))
        cw_s = sw / 32.0
        for k in range(32):
            x_k = sx0 + k * cw_s
            col = tuple(int(round(v * 255)) for v in strip[k]) if k < n_vis else PANEL
            d.rectangle([x_k, sy0, x_k + cw_s - 2, sy0 + sh], fill=col, outline=BORDER if k >= n_vis else None)
        d.rectangle([sx0, sy0, sx0 + sw, sy0 + sh], outline=dim(WHITE, 0.4), width=1)
        text(d, (sx0, sy0 - 16), "far 5.3", F("mono", 16), MUTED)
        text(d, (sx0 + sw, sy0 - 16), "near 2.8 (final pixel)", F("mono", 16), CORAL, 1, "rs")
        text(d, (cx, sy0 + sh + 42), "Real accumulated RGB along the center ray of the 619 B model", F("mono", 16), MUTED, 1, "ms")


def beat3(i):
    j = max(i, 0)
    st_idx = len(STAGE_WINDOWS) - 1
    for k, (a0, a1) in enumerate(STAGE_WINDOWS):
        if a0 <= j < a1:
            st_idx = k; break
    w0, w1 = STAGE_WINDOWS[st_idx]
    local_t = clamp((j - w0) / max(w1 - w0, 1))
    kicker, title, desc, accent = STAGE_INFO[st_idx]

    img = canvas()
    d = ImageDraw.Draw(img)
    header(d, 3, "Every line, explained", "All 10 lines of the 619 B file \u2014 only the raw weight bytes stay compressed.")

    # Full-width readable code panel (mono 20!)
    d.rounded_rectangle([M - 12, 184, W - M + 12, 488], radius=12, fill=PANEL, outline=BORDER, width=1)
    fm = F("mono", 19.5)
    for row_i, (ln, txt, sg) in enumerate(CODE_DISPLAY):
        yy = 219 + row_i * 28
        is_active = (sg == st_idx)
        if is_active:
            d.rectangle([M - 4, yy - 18, W - M + 4, yy + 8], fill=dim(accent, 0.14))
            d.rectangle([M - 12, yy - 18, M - 8, yy + 8], fill=accent)
        ln_col = accent if is_active else DIM
        tx_col = WHITE if is_active else dim(INK, 0.44)
        text(d, (M + 2, yy), ln, F("mono", 15), ln_col)
        text(d, (M + 38, yy), txt, fm, tx_col)

    sa = ease_out(ramp(local_t, 0.0, 0.14))
    text(d, (M, 536), kicker, F("monob", 18), accent, sa)
    for k in range(len(STAGE_INFO)):
        dx = W - M - (len(STAGE_INFO) - 1 - k) * 20
        aa_circle(img, dx, 530, 4.5, accent if k == st_idx else DIM, 1.0, 0)
    d = ImageDraw.Draw(img)
    text(d, (M, 582), title, F("b", 38), WHITE, sa)
    text(d, (M, 618), desc, F("r", 21), MUTED, sa)

    d.rounded_rectangle([M - 12, 646, W - M + 12, 954], radius=14, fill=(7, 8, 12), outline=dim(accent, 0.35), width=1)
    draw_stage_graphic(img, d, st_idx, local_t, accent)

    d = ImageDraw.Draw(img)
    bw = W - 2 * M
    d.line([(M, 994), (M + bw, 994)], fill=BORDER, width=2)
    d.line([(M, 994), (M + bw * clamp(j / 900.0), 994)], fill=accent, width=2)
    return img


# ------------------------------------------------------------------ Beat 4: Bridge 619 B -> 24.5 KB (8.0 s)
BRIDGE_SWAPS = [
    ("Depth", "1 matrix looped 8\u00d7 (13\u00d713)", "4 separate layers (85\u00d785)", LIME),
    ("Sampling", "32 fixed depths along ray", "64 steps inside a tight 3D box", GOLD),
    ("Surface", "exp(\u2212a/4) soft fog density", "NeuS SDF sharp surface", CORAL),
    ("Storage", "1 ASCII char per weight", "Mixed precision + rANS95", CYAN),
    ("Lighting", "3-number camera sun gain", "Learned view-direction input", VIOLET),
]


def beat4(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    header(d, 4, "From 619 B to 24.5 KB",
           "Under 1 KB, one matrix loops 8 times. At 24.5 KB, there is room for 4 separate ones.")

    # Column labels
    text(d, (M + 168, 224), "619 B  (20.85 dB)", F("monob", 18), LIME)
    text(d, (M + 558, 224), "24.5 KB  (31.59 dB)", F("monob", 18), CORAL)
    d.line([(M, 240), (W - M, 240)], fill=BORDER, width=1)

    for k, (key, old_v, new_v, col) in enumerate(BRIDGE_SWAPS):
        start = 10 + k * 34
        p, dy = reveal(j, start, 20, 10)
        ry = 286 + k * 124 + dy
        d.rounded_rectangle([M, ry - 26, W - M, ry + 72], radius=12, fill=PANEL, outline=dim(col, 0.5 * p), width=1)
        d.rectangle([M, ry - 26, M + 5, ry + 72], fill=dim(col, p))
        text(d, (M + 26, ry + 29), key, F("b", 22), WHITE, p)
        text(d, (M + 168, ry + 29), old_v, F("r", 20), MUTED, p)
        arrow_h(img, M + 474, ry + 22, M + 536, col, p, 2.5, 9)
        d = ImageDraw.Draw(img)
        text(d, (M + 558, ry + 29), new_v, F("b", 21), WHITE, p)

    p, _ = reveal(j, 190, 18, 8)
    text(d, (W / 2, 974), "Same pure 3D raymarching core \u2014 upgraded at every stage.", F("r", 22), MUTED, p, "ms")
    return img


# ------------------------------------------------------------------ Beat 5: Row-by-Row Diff (15.0 s)
DIFF_KEYS = ["Network", "Input", "Surface", "Numbers", "File", "Resolution"]
DIFF_COLS = [
    ("Full NeRF", "ECCV 2020", "4.77 MB", "weights alone", VIOLET, [
        "2\u00d7 8\u00d7256 ReLU",
        "60-dim PE + view",
        "192 hierarchical",
        "raw float32",
        "1,191,688 floats",
        "800\u00d7800 Lego",
    ]),
    ("Tiny NeRF", "Minimal baseline", "1.93 MB", "weights alone", GOLD, [
        "1\u00d7 8\u00d7256 ReLU",
        "39-dim PE only",
        "64 uniform rays",
        "raw float32",
        "481,796 floats",
        "100\u00d7100 Lego",
    ]),
    ("smolNeRF", "Our best model", "24.5 KB", "code + weights", CORAL, [
        "4\u00d785 untied sine",
        "signed xyz + view",
        "64 NeuS box steps",
        "mixed 49/95/9025",
        "rANS95 ASCII",
        "100\u00d7100 (31.59 dB)",
    ]),
]


def beat5(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    header(d, 5, "What changed", "Full NeRF (2020)  \u00b7  Tiny NeRF  \u00b7  smolNeRF  (live param counts)")

    # Determine highlighted row (65 fr per row, then all lit at end)
    active_row = -1
    if j >= 24 and j < 24 + 6 * 60:
        active_row = (j - 24) // 60

    x_keys = M
    col_x = [M + 148, M + 414, M + 680]
    col_w = 248

    # Column headers
    for ci, (name, sub, sz, note, col, _) in enumerate(DIFF_COLS):
        cx = col_x[ci]
        d.rounded_rectangle([cx, 194, cx + col_w, 336], radius=12, fill=PANEL, outline=dim(col, 0.9 if ci == 2 else 0.5), width=2 if ci == 2 else 1)
        d.rectangle([cx, 194, cx + col_w, 199], fill=col)
        text(d, (cx + 18, 228), name, F("b", 25), WHITE)
        text(d, (cx + 18, 250), sub, F("mono", 13), MUTED)
        text(d, (cx + 18, 298), sz, F("b", 40), col)
        text(d, (cx + 18, 322), note, F("mono", 14), WHITE if ci == 2 else MUTED)

    # 6 matching rows revealed & spotlighted one at a time
    DIFF_COLS[2][5][4] = f"{G['n_tot']:,} w  (rANS95)"
    for ri, key in enumerate(DIFF_KEYS):
        ry = 382 + ri * 84
        seen = 1.0 if j >= 24 + ri * 60 else 0.14
        is_lit = (active_row == ri) or (active_row == -1 and j >= 384)
        bright = 1.0 if is_lit else (0.34 if seen > 0.5 else 0.14)
        if active_row == ri:
            d.rounded_rectangle([M - 10, ry - 26, W - M + 10, ry + 40], radius=10, fill=(18, 21, 30), outline=dim(CORAL, 0.5), width=1)
        else:
            d.line([(M, ry + 42), (W - M, ry + 42)], fill=dim(BORDER, 0.6))
        text(d, (x_keys, ry + 14), key, F("b", 20), WHITE if is_lit else MUTED, bright)
        for ci, (_, _, _, _, col, vals) in enumerate(DIFF_COLS):
            c_txt = (WHITE if ci == 2 else INK) if is_lit else MUTED
            text(d, (col_x[ci] + 18, ry + 14), vals[ri], F("b" if ci == 2 and is_lit else "r", 20), c_txt, bright)

    p, dy = reveal(j, 384, 20, 8)
    d.rounded_rectangle([M, 916 + dy, W - M, 982 + dy], radius=12, fill=dim(CORAL, 0.08 * p), outline=dim(CORAL, 0.45 * p), width=1)
    text(d, (W / 2, 956 + dy), "Trained at 100\u00d7100 on 100 upper-hemisphere views  \u00b7  no mirroring  \u00b7  no zip libraries",
         F("r", 20), WHITE, p, "ms")
    return img


# ------------------------------------------------------------------ Beat 6: Live NeuS Slice Raymarch (11.0 s)
T_FAR, T_NEAR = 5.8, 2.3


def march_frame(tau: float) -> np.ndarray:
    mask, t, s, alpha, rgb = G["march"]
    inc = np.clip((t - tau) / s[:, None] + 0.5, 0, 1)
    wts = -np.diff(np.cumprod(1.0 - alpha * inc, -1), 1, -1, 1)
    col = (wts[:, :, None] * rgb).sum(1)
    if tau > T_NEAR + 0.05:
        band = np.clip(1 - np.abs(t - tau) / 0.07, 0, 1)
        col = col + (wts * band).sum(1)[:, None] * (np.array(CYAN, "f") / 255) * 0.85
    out = np.zeros((10000, 3), "f")
    out[mask] = col
    return (np.clip(out, 0, 1).reshape(100, 100, 3) * 255).astype(np.uint8)


def beat6(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    header(d, 6, "Rendering 3D, slice by slice",
           "Best model (24.5 KB)  \u00b7  4 untied sine layers  \u00b7  64 NeuS steps per ray")

    sweep = ease_io(ramp(j, 20, 220))
    tau = T_FAR - (T_FAR - T_NEAR) * sweep
    RX, RY, RS = M, 198, 456
    put(img, march_frame(tau), RX, RY, RS)
    # Crosshair on the EXACT foreground pixel plotted at right!
    chx = RX + (G["ray_px"] + 0.5) * RS / 100.0
    chy = RY + (G["ray_py"] + 0.5) * RS / 100.0
    aa_circle(img, chx, chy, 11, WHITE, 0.9, 1.5)
    aa_line(img, (chx - 16, chy), (chx - 6, chy), WHITE, 0.9, 1.5)
    aa_line(img, (chx + 6, chy), (chx + 16, chy), WHITE, 0.9, 1.5)
    aa_line(img, (chx, chy - 16), (chx, chy - 6), WHITE, 0.9, 1.5)
    aa_line(img, (chx, chy + 6), (chx, chy + 16), WHITE, 0.9, 1.5)
    d = ImageDraw.Draw(img)

    ty = RY + RS + 38
    d.line([(RX, ty), (RX + RS, ty)], fill=DIM, width=2)
    mx = RX + RS * sweep
    d.line([(mx, ty - 8), (mx, ty + 8)], fill=WHITE, width=2)
    text(d, (min(max(mx, RX + 48), RX + RS - 48), ty - 16), f"t = {tau:.2f}", F("mono", 17), WHITE, 1, "ms")
    text(d, (RX, ty + 26), f"far {T_FAR} (start)", F("mono", 15), MUTED)
    text(d, (RX + RS, ty + 26), f"{T_NEAR} near", F("mono", 15), MUTED, 1, "rs")
    text(d, (RX, ty + 58), "Crosshair marks the pixel plotted at right.", F("r", 18), DIM)

    # Right top: 4 equations cleanly fitting inside 446px column
    ex = 566
    eq_specs = [
        ("1. sample along ray", 214, 18, 76),
        ("2. 4 untied sine layers", 322, 72, 134),
        ("3. NeuS surface step", 430, 128, 192),
        ("4. blend far to near", 538, 186, 330),
    ]
    for k, (lbl, ey, s0, s1) in enumerate(eq_specs):
        seen = ramp(j, s0, 16)
        lit = ramp(j, s0, 12) * (1 - ramp(j, s1, 14)) if k < 3 else ramp(j, s0, 14)
        text(d, (ex, ey), lbl, F("mono", 15), mix(DIM, WHITE, lit), seen)
        put_mask(img, G["eq"][k], ex - 2, ey + 14, mix(MUTED, WHITE, lit), seen)

    # Right bottom: REAL center-ray physics plot with corrected "contribution" label
    gx0, gy0, gw, gh = ex, 682, W - M - ex, 240
    d.rounded_rectangle([gx0, gy0, gx0 + gw, gy0 + gh], radius=12, fill=PANEL, outline=BORDER, width=1)
    text(d, (gx0 + 18, gy0 + 28), "Plotted pixel ray", F("mono", 15), WHITE)
    runs(d, gx0 + 18, gy0 + 50, [("T(t) remaining", F("mono", 13), CORAL), ("  \u00b7  ", F("mono", 13), DIM),
                                 ("w(t) contribution", F("mono", 13), LIME)], 1.0, "l")
    px0, py_b, pw_r, ph_r = gx0 + 20, gy0 + gh - 34, gw - 40, 126
    d.line([(px0, py_b), (px0 + pw_r, py_b)], fill=DIM)
    rt, rw, rT = G["ray_t"], G["ray_w"], G["ray_T"]
    w_norm = rw / max(float(rw.max()), 1e-4)
    vis = np.where(rt >= tau)[0]
    if len(vis) >= 2:
        pts_T = [(px0 + (T_FAR - float(rt[k])) / (T_FAR - T_NEAR) * pw_r, py_b - float(rT[k]) * ph_r) for k in vis]
        pts_w = [(px0 + (T_FAR - float(rt[k])) / (T_FAR - T_NEAR) * pw_r, py_b - float(w_norm[k]) * ph_r) for k in vis]
        aa_shape(img, pts_T, CORAL, 0.92, 2.5, closed=False)
        aa_shape(img, pts_w, LIME, 1.0, 2.8, closed=False)
    cx_t = px0 + (T_FAR - tau) / (T_FAR - T_NEAR) * pw_r
    d = ImageDraw.Draw(img)
    d.line([(cx_t, py_b - ph_r - 6), (cx_t, py_b)], fill=dim(WHITE, 0.45), width=1)
    text(d, (px0, py_b + 20), "far 5.8", F("mono", 13), DIM)
    text(d, (px0 + pw_r, py_b + 20), "near 2.3", F("mono", 13), DIM, 1, "rs")

    text(d, (W / 2, 994), "All surface weight locks onto one crisp spike instead of fuzzy haze.", F("r", 20), MUTED, ramp(j, 140, 20), "ms")
    return img


# ------------------------------------------------------------------ Beat 7: Best Model vs GT 400x400 + Error Map (12.0 s)
def beat7(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    st = T["r6_studio.py"]
    header(d, 7, "Best model vs. Ground Truth",
           f"r6_studio.py ({st['bytes']:,} B total, code + weights)  \u00b7  exact 4\u00d7 view of 100\u00d7100 test images")

    # Exact 4x integer upscale (400x400) so every 100x100 pixel is a crisp 4x4 block!
    HS = 400
    gap_h = 56
    hx0 = (W - (2 * HS + gap_h)) // 2
    hy0 = 192
    err_blend = ease_io(ramp(j, 215, 22))
    wipe = 0.5 - 0.42 * math.cos(clamp((j - 12) / 185.0) * 2.0 * math.pi)
    hero_views = [(1, "side-3/4"), (5, "low-angle")]
    for idx, (vk, tag) in enumerate(hero_views):
        vx = hx0 + idx * (HS + gap_h)
        gt_f = np.clip(G["gt"][vk], 0.0, 1.0)
        pr_f = np.clip(st["preds"][vk], 0.0, 1.0)
        gt_im = Image.fromarray((gt_f * 255).astype(np.uint8)).resize((HS, HS), Image.Resampling.NEAREST)
        pr_im = Image.fromarray((pr_f * 255).astype(np.uint8)).resize((HS, HS), Image.Resampling.NEAREST)
        diff = np.clip(np.abs(gt_f - pr_f).mean(-1) * 10.0, 0.0, 1.0)
        err_rgb = np.stack([diff * 255, (diff ** 1.4) * 120, (diff ** 2.2) * 80], axis=-1).astype(np.uint8)
        err_im = Image.fromarray(err_rgb).resize((HS, HS), Image.Resampling.NEAREST)

        split_x = int(round(HS * wipe))
        comp = pr_im.copy()
        if split_x > 0:
            comp.paste(gt_im.crop((0, 0, split_x, HS)), (0, 0))
        if err_blend > 0:
            comp = Image.blend(comp, err_im, err_blend)
        a = ramp(j, 4 + idx * 6, 14)
        img.paste(comp.point(lambda v: int(v * a)), (vx, hy0))
        d = ImageDraw.Draw(img)
        d.rectangle([vx, hy0, vx + HS, hy0 + HS], outline=dim(BORDER, a), width=1)
        if err_blend < 0.85:
            la = a * (1.0 - err_blend)
            d.line([(vx + split_x, hy0), (vx + split_x, hy0 + HS)], fill=dim(WHITE, 0.9 * la), width=2)
            text(d, (vx + 12, hy0 + 28), "GT", F("monob", 16), WHITE, la)
            text(d, (vx + HS - 12, hy0 + 28), "24.5 KB", F("monob", 16), CORAL, la, "rs")
        if err_blend > 0.15:
            text(d, (vx + 12, hy0 + 28), "|GT \u2212 ours| \u00d7 10 error map", F("monob", 15), GOLD, a * err_blend)
        elev = G["elevs"][vk]
        runs(d, vx + HS / 2, hy0 + HS + 28, [
            (f"V{100+vk} \u00b7 {elev:.0f}\u00b0 {tag}  \u00b7  ", F("mono", 16), MUTED),
            (f"{st['psnrs'][vk]:.2f} dB", F("monob", 16), CORAL),
        ], a, "c")

    # Compact 6-view locked unseen strip below
    S = 120
    pitch = (W - 2 * M - S) / 5
    sy_gt, sy_pr = 660, 788
    text(d, (M, sy_gt - 10), "All 6 locked unseen test views  (GT top, 24.5 KB bottom)", F("mono", 14), DIM)
    for k in range(6):
        x = int(round(M + k * pitch))
        a = ramp(j, 24 + 4 * k, 12)
        put(img, (np.clip(G["gt"][k], 0, 1) * 255).astype(np.uint8), x, sy_gt, S, a)
        put(img, (st["preds"][k] * 255).astype(np.uint8), x, sy_pr, S, a)
        text(d, (x + S / 2, sy_pr + S + 18), f"{st['psnrs'][k]:.2f} dB", F("mono", 15), WHITE, a, "ms")
        text(d, (x + S / 2, sy_pr + S + 36), f"V{100+k} \u00b7 {G['elevs'][k]:.0f}\u00b0", F("mono", 13), DIM, a, "ms")

    p, _ = reveal(j, 40, 16, 6)
    runs(d, W / 2, 1004, [
        (f"{st['psnr']:.2f} dB", F("b", 38), CORAL),
        ("  mean  \u00b7  ", F("l", 24), WHITE),
        (f"{st['pmin']:.2f}\u2013{st['pmax']:.2f} dB across {min(G['elevs']):.0f}\u00b0\u2013{max(G['elevs']):.0f}\u00b0", F("mono", 16), MUTED),
    ], p, "c")
    return img


# ------------------------------------------------------------------ Beat 8: Bits/Weight Compression Cascade (11.0 s)
def beat8(i):
    j = max(i, 0)
    st = T["r6_studio.py"]
    emp, cdf = G["hist_emp"], G["hist_cdf"]
    img = canvas()
    d = ImageDraw.Draw(img)
    header(d, 8, "Inside 24.5 KB: compression",
           f"Live data from r6_studio.py  \u00b7  {G['n_tot']:,} total weights in {st['bytes']:,} ASCII bytes")

    # Top panel: REAL 49-level histogram + 0-byte Gaussian curve (LIME weights, GOLD prior)
    px0, py0, pw, ph = M, 198, W - 2 * M, 286
    d.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=14, fill=PANEL, outline=BORDER, width=1)
    text(d, (px0 + 24, py0 + 34), f"Actual 49-level weights  ({G['n_hid']:,} hidden)", F("mono", 15), MUTED)
    runs(d, px0 + pw - 24, py0 + 34, [("empirical", F("mono", 15), LIME), ("  \u00b7  ", F("mono", 15), DIM),
                                      (f"1-float bell curve (\u03c4={G['studio_tau']})", F("mono", 15), GOLD)], 1.0, "r")

    hx0, hy_base, hw, hh = px0 + 36, py0 + ph - 40, pw - 72, 182
    mx_h = max(float(emp.max()), float(cdf.max())) * 1.08
    bw_bin = hw / 49.0
    grow_h = ease_out(ramp(j, 10, 52))
    for k in range(49):
        bh = (emp[k] / mx_h) * hh * grow_h
        bx = hx0 + k * bw_bin + 1.5
        d.rectangle([bx, hy_base - bh, bx + bw_bin - 3, hy_base], fill=dim(LIME, 0.72))
    d.line([(hx0, hy_base), (hx0 + hw, hy_base)], fill=DIM)
    curve_p = ease_io(ramp(j, 48, 50))
    n_pts = int(49 * curve_p)
    if n_pts >= 2:
        pts = [(hx0 + (k + 0.5) * bw_bin, hy_base - (cdf[k] / mx_h) * hh) for k in range(n_pts)]
        aa_shape(img, pts, GOLD, 1.0, 3.0, closed=False)
    d = ImageDraw.Draw(img)
    text(d, (hx0, hy_base + 24), "\u22121.0", F("mono", 14), DIM)
    text(d, (hx0 + hw / 2, hy_base + 24), "0.0 (most weights cluster near zero)", F("mono", 14), MUTED, 1, "ms")
    text(d, (hx0 + hw, hy_base + 24), "+1.0", F("mono", 14), DIM, 1, "rs")

    # Middle: Hero metric = BITS PER WEIGHT (live!)
    fy = 524
    bpw_b95 = G["raw_b95_hid"] * 8.0 / G["n_hid"]
    bpw_rans = G["studio_hid_b"] * 8.0 / G["n_hid"]
    stages = [
        ("Raw float32", "32.0 b/w", f"{hb(G['fp32_bytes'])} total", VIOLET),
        ("Base-95 levels", f"{bpw_b95:.2f} b/w", f"{hb(G['raw_b95_hid'])} hidden", LIME),
        ("rANS95 ASCII", f"{bpw_rans:.2f} b/w", f"{hb(G['studio_hid_b'])} (\u2212{G['rans_saving_pct']:.1f}%)", CORAL),
    ]
    cw_s = 282
    for si, (lbl, val, sub, cc) in enumerate(stages):
        p, dy = reveal(j, 82 + si * 34, 24, 12)
        sx = M + si * (cw_s + 49)
        d.rounded_rectangle([sx, fy + dy, sx + cw_s, fy + 166 + dy], radius=14, fill=PANEL, outline=dim(cc, p * (0.95 if si == 2 else 0.55)), width=2 if si == 2 else 1)
        text(d, (sx + cw_s / 2, fy + 38 + dy), lbl, F("mono", 16), MUTED, p, "ms")
        text(d, (sx + cw_s / 2, fy + 100 + dy), val, F("b", 44), cc, p, "ms")
        text(d, (sx + cw_s / 2, fy + 140 + dy), sub, F("mono", 15), WHITE if si == 2 else DIM, p, "ms")
        if si < 2:
            pa = ease_out(ramp(j, 106 + si * 34, 16))
            arrow_h(img, sx + cw_s + 8, fy + 83, sx + cw_s + 41, WHITE, pa, 2.5, 8)
            d = ImageDraw.Draw(img)

    # Bottom stacked byte bar for the entire 24,505 B file
    p, dy = reveal(j, 174, 24, 10)
    by = 758 + dy
    text(d, (M, by - 14), f"Complete file: {st['bytes']:,} B ({st['bytes']*8/G['n_tot']:.2f} b/w including code & I/O)", F("mono", 15), MUTED, p)
    parts = [
        ("Python + decoder", st["code"], CYAN),
        ("Mixed I/O bytes", G["studio_io_b"], GOLD),
        ("rANS95 hidden", G["studio_hid_b"], CORAL),
    ]
    bx = M
    bar_w = W - 2 * M
    grow_b = ease_out(ramp(j, 178, 36))
    for lbl, nb, cc in parts:
        seg_w = max(8, bar_w * (nb / st["bytes"]) * grow_b)
        d.rectangle([bx, by, bx + seg_w, by + 34], fill=dim(cc, p))
        bx += seg_w
    for k, (lbl, nb, cc) in enumerate(parts):
        lx = M + k * 320
        d.rectangle([lx, by + 58, lx + 12, by + 70], fill=dim(cc, p))
        runs(d, lx + 22, by + 71, [(f"{nb:,} B", F("b", 22), cc), (f" ({nb/st['bytes']*100:.1f}%)", F("mono", 15), MUTED)], p)
        text(d, (lx + 22, by + 98), lbl, F("r", 18), INK, p)

    p2, _ = reveal(j, 218, 18, 6)
    runs(d, W / 2, 954, [
        (f"{st['bytes']/RAW_IMG_B*100:.1f}%", F("b", 28), CORAL),
        (" of one uncompressed 100\u00d7100\u00d73 image (30,000 B)", F("r", 23), WHITE),
    ], p2, "c")
    text(d, (W / 2, 994), f"Curve rebuilt from 1 float (\u03c4={G['studio_tau']})  \u00b7  load & decode {st['load_ms']:.0f} ms in pure NumPy",
         F("mono", 15), DIM, p2, "ms")
    return img


# ------------------------------------------------------------------ Beat 9: Exact Linear Scale + End Card (16.0 s)
def scale_card(j):
    st = T["r6_studio.py"]
    img = canvas()
    d = ImageDraw.Draw(img)
    text(d, (M, 52), "smolNeRF  \u00b7  Round 6", F("mono", 14), DIM)
    text(d, (W - M, 52), "9 / 9", F("mono", 14), DIM, 1.0, "rs")
    text(d, (M, 122), "True linear scale", F("b", 50), WHITE)
    text(d, (M, 160), "1 px\u00b2 = 10 bytes. Zero log tricks. Code + weights vs. weights alone.", F("r", 21), MUTED)

    # Exact Full NeRF rectangle: 954 x 500 = 477,000 px^2 = 4.77 MB (matches 4,766,752 B within 0.07%!)
    x0, y0, fw, fh = 63, 186, 954, 500
    x1, y1 = x0 + fw, y0 + fh
    cw = int(fw * ease_out(ramp(j, 0, 32)))
    tw = int(round(TINY_NERF_B / B_PER_PX2 / fh))
    ctw = int(tw * ease_out(ramp(j, 12, 32)))
    if ctw > 2:
        d.rectangle([x0, y0, x0 + ctw, y1], fill=dim(GOLD, 0.05))
    for gx in range(x0 + 100, x0 + cw, 100):
        d.line([(gx, y0), (gx, y1)], fill=dim(VIOLET, 0.13))
    if cw > 2:
        for gy in range(y0 + 100, y1, 100):
            d.line([(x0, gy), (x0 + cw, gy)], fill=dim(VIOLET, 0.13))
        d.rectangle([x0, y0, x0 + cw, y1], outline=dim(VIOLET, 0.80))
    if ctw > 2:
        d.rectangle([x0, y0, x0 + ctw, y1], outline=dim(GOLD, 0.85))
    a = ramp(j, 26, 14)
    text(d, (x1 - 18, y0 + 36), "Full NeRF (ECCV 2020)", F("b", 22), VIOLET, a, "rs")
    text(d, (x1 - 18, y0 + 60), f"{FULL_NERF_B:,} B  \u00b7  weights alone", F("mono", 14), mix(VIOLET, MUTED, 0.5), a, "rs")
    text(d, (x1 - 18, y0 + 82), "grid cell = 100 KB", F("mono", 13), DIM, a, "rs")
    a = ramp(j, 32, 14)
    text(d, (x0 + 18, y0 + 36), "Tiny NeRF", F("b", 22), GOLD, a)
    text(d, (x0 + 18, y0 + 60), f"{TINY_NERF_B:,} B  \u00b7  weights alone", F("mono", 14), mix(GOLD, MUTED, 0.5), a)

    ax, ay = x0 + 8, y1 - 8
    side = lambda b: math.sqrt(b / B_PER_PX2)  # noqa: E731
    rs = side(RAW_IMG_B)
    pop = ease_out(ramp(j, 42, 18))
    if pop > 0:
        ms_sm = side(st["bytes"]) * pop
        d.rectangle([ax, ay - ms_sm, ax + ms_sm, ay], fill=CORAL)
        dashed_rect(d, [ax, ay - rs, ax + rs, ay], dim(WHITE, 0.82 * pop), 4, 3)
    text(d, (x0, y1 + 26), f"That {rs:.0f} px corner holds 1 raw image (30 KB) and our entire 24.5 KB file.",
         F("mono", 15), MUTED, ramp(j, 54, 14))

    # 5.5x linear magnifier
    zp = ease_out(ramp(j, 68, 42))
    if zp > 0.01:
        MAG, LS = 5.5, 326
        lx0, ly0 = x1 - 24 - LS, y1 - 24 - LS
        cx0 = ax + (lx0 - ax) * zp
        cy0 = (ay - rs) + (ly0 - (ay - rs)) * zp
        cs = rs + (LS - rs) * zp
        cx1, cy1 = cx0 + cs, cy0 + cs
        aa_shape(img, [(ax + rs, ay - rs), (cx0, cy0), (cx0, cy1), (ax + rs, ay)], WHITE, 0.05 * zp)
        aa_line(img, (ax + rs, ay - rs), (cx0, cy0), WHITE, 0.35 * zp, 1.2)
        aa_line(img, (ax + rs, ay), (cx0, cy1), WHITE, 0.35 * zp, 1.2)
        d = ImageDraw.Draw(img)
        d.rectangle([cx0, cy0, cx1, cy1], fill=(5, 6, 9), outline=dim(WHITE, 0.65))
        la = ramp(j, 102, 20)
        if la > 0:
            text(d, (cx0, cy0 - 12), "5.5\u00d7 linear zoom", F("mono", 15), MUTED, la)
            bx, by = cx0 + 14, cy1 - 14
            m_raw = MAG * rs
            dashed_rect(d, [bx, by - m_raw, bx + m_raw, by], dim(WHITE, 0.72 * la), 7, 5)
            text(d, (bx + 10, by - m_raw + 22), "1 raw image  \u00b7  30 KB", F("mono", 14), dim(WHITE, 0.85), la)
            ms = MAG * side(st["bytes"])
            d.rectangle([bx, by - ms, bx + ms, by], fill=dim(CORAL, 0.24 * la), outline=dim(CORAL, la), width=2)
            runs(d, bx + 12, by - ms + 28, [(f"Best {st['hb']}", F("b", 18), CORAL), (f"  \u00b7  {st['psnr']:.2f} dB", F("r", 17), WHITE)], la)
            text(d, (bx + 12, by - ms + 50), f"{st['code']:,} B code + {st['weights']:,} B weights", F("mono", 13), MUTED, la)
            mp = MAG * side(G["mean_png"])
            dashed_rect(d, [bx, by - mp, bx + mp, by], dim(MUTED, la), 4, 3)
            text(d, (bx + 12, by - mp + 22), f"1 mean PNG  \u00b7  {hb(G['mean_png'])}", F("mono", 13), MUTED, la)

    # Bottom 3 clean linear bars — ZERO overlap!
    bx0, bw = 316, 404
    a = ramp(j, 126, 16)
    text(d, (M, 766), "Linear bars  \u00b7  100% = Full NeRF weights alone", F("mono", 15), DIM, a)
    rows = [
        ("Full NeRF", "weights alone", FULL_NERF_B, VIOLET),
        ("Tiny NeRF", "weights alone", TINY_NERF_B, GOLD),
        (f"Best {st['hb']}", "code + weights", st["bytes"], CORAL),
    ]
    for k, (label, kind, b_val, col) in enumerate(rows):
        y = 812 + k * 54
        ra = ramp(j, 132 + 10 * k, 16)
        grow = ease_out(ramp(j, 134 + 10 * k, 38))
        text(d, (M, y + 2), label, F("b", 21), col, ra)
        text(d, (M, y + 22), kind, F("mono", 13), DIM, ra)
        d.line([(bx0, y), (bx0 + bw, y)], fill=dim(WHITE, 0.12 * ra))
        wpx = bw * b_val / FULL_NERF_B * grow
        d.rectangle([bx0, y - 6, bx0 + max(2.0, wpx), y + 6], fill=dim(col, ra))
        if k == 0:
            note = f"{hb(FULL_NERF_B)}  \u00b7  100%"
        elif k == 1:
            note = f"{hb(TINY_NERF_B)}  \u00b7  {TINY_NERF_B/FULL_NERF_B*100:.1f}%"
        else:
            note = f"{FULL_NERF_B/b_val:,.0f}\u00d7 < Full  \u00b7  {TINY_NERF_B/b_val:,.0f}\u00d7 < Tiny"
        text(d, (bx0 + bw + 20, y + 6), note, F("mono", 15), col if k == 2 else MUTED, ra)

    p, dy = reveal(j, 186, 18, 8)
    runs(d, M, 996 + dy, [
        ("Best model: ", F("r", 23), MUTED),
        (f"{st['bytes']:,} B", F("b", 25), CORAL),
        (" total  \u00b7  ", F("r", 23), MUTED),
        (f"{FULL_NERF_B/st['bytes']:,.0f}\u00d7", F("b", 25), VIOLET),
        (" < Full NeRF  \u00b7  ", F("r", 23), MUTED),
        (f"{TINY_NERF_B/st['bytes']:,.0f}\u00d7", F("b", 25), GOLD),
        (" < Tiny NeRF", F("r", 23), WHITE),
    ], p)
    return img


def end_card(i, j):
    img = canvas()
    d = ImageDraw.Draw(img)
    st = T["r6_studio.py"]
    rgb, _, _ = G["dome_studio"]
    put(img, rgb[(i + 50) % len(rgb)], (W - 340) // 2, 102, 340)
    runs(d, W / 2, 558, [(st["hb"], F("b", 122), CORAL), ("   \u00b7   ", F("l", 56), DIM), (f"{st['psnr']:.2f} dB", F("l", 78), WHITE)], 1.0, "c")
    text(d, (W / 2, 636), f"Entire Python file: {st['code']:,} B code + {st['weights']:,} B weights.", F("r", 31), WHITE, 1, "ms")
    runs(d, W / 2, 694, [
        (f"{FULL_NERF_B/st['bytes']:,.0f}\u00d7", F("b", 26), VIOLET),
        (f" < Full NeRF ({FULL_NERF_B/1e6:.2f} MB)   \u00b7   ", F("r", 23), MUTED),
        (f"{TINY_NERF_B/st['bytes']:,.0f}\u00d7", F("b", 26), GOLD),
        (f" < Tiny NeRF ({TINY_NERF_B/1e6:.2f} MB)", F("r", 23), MUTED),
    ], 1, "c")
    text(d, (W / 2, 742), f"{st['bytes']/RAW_IMG_B*100:.1f}% of one uncompressed 100\u00d7100\u00d73 image ({RAW_IMG_B:,} B)", F("mono", 16), DIM, 1, "ms")
    d.line([(180, 824), (W - 180, 824)], fill=BORDER, width=1)
    text(d, (W / 2, 868), "Also verified down the extreme ladder (code + weights, no mirroring):", F("mono", 15), DIM, 1, "ms")
    ladder_parts = []
    for k, (fn_k, col_k) in enumerate(TIER_FILES[:-1]):
        rk = T[fn_k]
        ladder_parts.append((rk["hb"], F("monob", 16), col_k))
        suf = f" ({rk['psnr']:.2f} dB)" + ("   \u00b7   " if k < 3 else "")
        ladder_parts.append((suf, F("mono", 15), DIM))
    runs(d, W / 2, 904, ladder_parts, 1, "c")
    text(d, (W / 2, 994), "smolNeRF  \u00b7  Tiny-NeRF Lego 100\u00d7100  \u00b7  pure NumPy  \u00b7  printable ASCII",
         F("mono", 15), DIM, 1, "ms")
    return img


def beat9(i):
    j = max(i, 0)
    cut = 300
    t = j - (cut - XF // 2)
    if t < 0:
        return scale_card(j)
    if t >= XF:
        return end_card(i, j)
    return dissolve(scale_card(j), end_card(i, j), t)


# --------------------------------------------------------------- timeline (121.0 s)
BEATS = [
    (beat1, 210),  #  7.0 s — Hero opening
    (beat2, 330),  # 11.0 s — Code -> weight space morph (619 B)
    (beat3, 900),  # 30.0 s — Every line explained + live 13-tile 8x loop
    (beat4, 240),  #  8.0 s — Bridge: 619 B -> 24.5 KB (5 exact swaps)
    (beat5, 450),  # 15.0 s — Full vs Tiny vs smolNeRF row-by-row diff
    (beat6, 330),  # 11.0 s — Live NeuS slice raymarch + crosshair + physics
    (beat7, 360),  # 12.0 s — Best model vs GT (400x400) + |GT-ours|x10 error map
    (beat8, 330),  # 11.0 s — Inside 24.5 KB: bits/weight compression cascade
    (beat9, 480),  # 16.0 s — Exact true linear scale (fh=500) + End card
]
STARTS = [sum(n for _, n in BEATS[:k]) for k in range(len(BEATS))]
TOTAL = sum(n for _, n in BEATS)


def frame(g: int) -> Image.Image:
    b = max(k for k, s in enumerate(STARTS) if s <= g)
    img = BEATS[b][0](g - STARTS[b])
    half = XF // 2
    if b > 0 and g - STARTS[b] < half:
        img = dissolve(BEATS[b - 1][0](g - STARTS[b - 1]), img, g - (STARTS[b] - half))
    elif b + 1 < len(BEATS) and STARTS[b + 1] - g <= half:
        img = dissolve(img, BEATS[b + 1][0](g - STARTS[b + 1]), g - (STARTS[b + 1] - half))
    fade_a = (g + 1) / 13.0 if g < 12 else 1.0
    if g < 12:
        img = img.point(lambda v: int(v * fade_a))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", help="directory for cached dome pre-renders")
    ap.add_argument("--stills", help="write PNG stills here instead of encoding")
    ap.add_argument("--frames", default="", help="comma-separated global frame numbers")
    args = ap.parse_args()
    cache = Path(args.cache) if args.cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    print(f"smolNeRF editorial v2 ({TOTAL} frames = {TOTAL/FPS:.1f} s @ {FPS} fps)", flush=True)
    print("  starts:", STARTS, flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepare(cache)

        if args.stills:
            sd = Path(args.stills)
            sd.mkdir(parents=True, exist_ok=True)
            for g in [int(x) for x in args.frames.split(",") if x.strip()]:
                frame(g).save(sd / f"f{g:04d}.png")
                print(f"  still {g}", flush=True)
            return

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16",
            "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for g in range(TOTAL):
            proc.stdin.write(frame(g).tobytes())
            if g % 240 == 0:
                print(f"  frame {g}/{TOTAL} ({g/FPS:.1f}s)", flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
    print(f"wrote {out}  ({TOTAL} frames, {TOTAL/FPS:.1f} s, {out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
