#!/usr/bin/env python3
"""smolNeRF editorial film: six beats on pure black, 1080x1080 @ 30 fps.

Every number on screen is computed live: byte counts come from the submission
files (code = file minus the rb"..." weight literal), PSNRs from eval.py.

    /opt/anaconda3/bin/python experiments/make_editorial_video.py
    ... --stills DIR --frames 0,60,200   # dump PNG frames instead of encoding
    ... --cache DIR                       # reuse pre-rendered NeRF frames
"""

from __future__ import annotations

import argparse
import io
import math
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import eval as E  # noqa: E402
from true_scale_vis import pre_render_dome  # noqa: E402

W = H = 1080
FPS = 30
XF = 12  # cross-fade length between beats, frames
OUT = ROOT / "renders" / "smolnerf_editorial.mp4"
SUB = ROOT / "submissions"

BLACK = (0, 0, 0)
WHITE = (245, 245, 247)
MUTED = (122, 130, 144)
DIM = (68, 75, 87)
INK = (201, 206, 214)
LIME = (180, 245, 83)
CYAN = (92, 225, 230)
GOLD = (255, 202, 58)
CORAL = (255, 93, 115)
VIOLET = (185, 131, 255)

FULL_NERF_B = 4766752  # ECCV 2020 NeRF, coarse + fine, fp32 weights alone
TINY_NERF_B = 1927184  # original tiny_nerf, 8x256 fp32 weights alone
RAW_IMG_B = 30000
B_PER_PX2 = 10.0
M = 84  # page margin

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
    return clamp((i - start) / dur)


def ease_out(t: float) -> float:
    return 1.0 - (1.0 - clamp(t)) ** 3


def ease_io(t: float) -> float:
    t = clamp(t)
    return t * t * (3 - 2 * t)


def reveal(i: float, start: float, dur: float = 14, rise: float = 12):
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
    """Inline multi-style text on one baseline. parts = [(string, font, colour)]."""
    total = sum(f.getlength(s) for s, f, _ in parts)
    cx = x - total / 2 if align == "c" else x - total if align == "r" else x
    for s, f, c in parts:
        text(d, (cx, y), s, f, c, a)
        cx += f.getlength(s)
    return total


def aa_shape(img, pts, col, a: float = 1.0, width: float = 0, closed: bool = True):
    """Anti-aliased polygon (width=0) or polyline, via a 4x supersampled mask."""
    if a <= 0.004:
        return
    S = 4
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = int(width) + 2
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


def arrow(img, x0, y, x1, col, a: float = 1.0, width: float = 2.0, head: float = 9):
    aa_line(img, (x0, y), (x1, y), col, a, width)
    aa_shape(img, [(x1 - head, y - head * 0.8), (x1, y), (x1 - head, y + head * 0.8)], col, a, width=width, closed=False)


def dashed_rect(d, box, col, dash: int = 6, gap: int = 4):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    for x in range(x0, x1, dash + gap):
        d.line([(x, y0), (min(x + dash, x1), y0)], fill=col)
        d.line([(x, y1), (min(x + dash, x1), y1)], fill=col)
    for y in range(y0, y1, dash + gap):
        d.line([(x0, y), (x0, min(y + dash, y1))], fill=col)
        d.line([(x1, y), (x1, min(y + dash, y1))], fill=col)


def put(img, arr, x, y, size, a: float = 1.0):
    """Float a render on the black canvas: 'lighter' compositing, so its black background erases nothing."""
    if a <= 0.004:
        return
    im = arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
    im = im.resize((size, size), Image.Resampling.LANCZOS)
    if a < 1:
        im = im.point(lambda v: int(v * a))
    box = (int(x), int(y), int(x) + size, int(y) + size)
    img.paste(ImageChops.lighter(img.crop(box), im), box)


def folio(d, n: int, a: float = 1.0, m: int = M):
    text(d, (m, 58), "smolNeRF", F("mono", 14), DIM, a)
    text(d, (W - m, 58), f"{n} / 6", F("mono", 14), DIM, a, "rs")


def fade(img, a: float):
    return img if a >= 1 else img.point(lambda v: int(v * clamp(a)))


def dissolve(img_a, img_b, t: float):
    """Fade through black over XF frames with a short overlap, so two titles never sit on top of each other."""
    return ImageChops.add(fade(img_a, 1 - ease_io((t + 0.5) / 6.5)), fade(img_b, ease_io((t - 5.0) / 6.5)))


def hb(n: float) -> str:
    if n < 1000:
        return f"{int(n)} B"
    return f"{n / 1000:.2f} KB" if n < 10000 else f"{n / 1000:.1f} KB"


def math_mask(tex: str, em_px: float) -> Image.Image:
    """LaTeX-style maths as an alpha mask (matplotlib mathtext, Computer Modern, 300 dpi)."""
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
TIER_DEFS = [
    ("r3_nosym_20db.py", LIME),
    ("r5_s1k_neus.py", CYAN),
    ("r6_subpng.py", GOLD),
    ("r6_studio.py", CORAL),
]
T: list[dict] = []
G: dict = {}


def load_dome(t, n, cache: Path | None):
    f = cache / f"dome_{t['name']}_{n}.npz" if cache else None
    if f and f.exists():
        z = np.load(f)
        rgb, az, el = z["rgb"], z["az"], z["el"]
    else:
        fr = pre_render_dome(E, t["fn"], G["focal"], n_frames=n)
        rgb = np.stack([np.asarray(im) for im, _, _ in fr])
        az = np.array([a for _, a, _ in fr])
        el = np.array([e for _, _, e in fr])
        if f:
            np.savez_compressed(f, rgb=rgb, az=az, el=el)
    e = np.clip((np.minimum(np.arange(100), 99 - np.arange(100)) + 0.5) / 8, 0, 1)
    e = e * e * (3 - 2 * e)  # display-only: fade the outer 8 px of each 100 px tile to black
    return (rgb * (e[:, None] * e[None, :])[None, :, :, None]).astype(np.uint8), az, el


def studio_samples(ns, p, f, beta_half: float):
    """The r6_studio.py (L=4 NeuS SDF, mio=1) render maths, stopped just before compositing."""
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


def prepare(cache: Path | None):
    imgs, poses, focal = E.load_test_data()
    _, mean_png = E.single_image_refs(imgs)
    G.update(focal=focal, gt=imgs, poses=poses, mean_png=mean_png)
    for fname, col in TIER_DEFS:
        path = SUB / fname
        raw, src = E.audit_source(path)
        fn = E.load_renderer(src, path)
        res = E.evaluate_submission(path, imgs, poses, focal)
        weights = sum(len(a or b or c) for a, b, c in re.findall(r'rb"""(.*?)"""|rb\'\'\'(.*?)\'\'\'|rb"(.*?)"', src, re.S))
        T.append(
            dict(name=path.stem, file=fname, col=col, src=src, fn=fn, bytes=len(raw), weights=weights,
                 code=len(raw) - weights, psnr=res["psnr_mean"], pmin=res["psnr_min"], pmax=res["psnr_max"],
                 psnrs=res["psnrs"], preds=res["preds"], hb=hb(len(raw)))
        )
        print(f"  {fname}: {len(raw)} B = {len(raw) - weights} code + {weights} weights, {res['psnr_mean']:.2f} dB", flush=True)

    print("pre-rendering dome fly-arounds ...", flush=True)
    G["dome1"] = load_dome(T[3], 105, cache)
    G["dome5"] = [load_dome(t, 135, cache) for t in T]

    # Beat 2: the 619-byte file, its weight literal and the dequantised matrix
    src = T[0]["src"]
    m = re.search(r'rb"(.*?)"', src, re.S)
    G["w0"], G["w1"] = m.start(1), m.end(1)
    G["Q"] = np.frombuffer(m.group(1).encode("ascii"), "B").reshape(22, 13) / 40 - 2

    # Beat 3: per-sample NeuS opacities and colours of the Studio file at a 3/4 hero view
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pose = E.pose_spherical(42.0, -32.0, 4.0311284)
        ns = T[3]["fn"].__globals__
        mb = re.search(r"tanh\(([0-9.eE+-]+)\*", T[3]["src"])
        assert mb, "Could not find beta_half in Studio source"
        beta_half = float(mb.group(1))
        G["march"] = studio_samples(ns, pose, np.float32(focal), beta_half)
        mask, _, _, alpha, rgb = G["march"]
        full = np.zeros((10000, 3), "f")
        wts = -np.diff(np.cumprod(1.0 - alpha, -1), 1, -1, 1)
        full[mask] = (wts[:, :, None] * rgb).sum(1)
        ref = np.asarray(T[3]["fn"](pose, float(focal)), "f").reshape(-1, 3)
    err = float(np.abs(full - ref).max())
    assert err < 1e-3, f"ray-march re-implementation differs from r(): {err}"
    G["eq"] = [
        math_mask(r"\mathbf{x}_i=\mathbf{o}+t_i\,\mathbf{d}", 44),
        math_mask(r"\mathbf{h}\leftarrow\sin(\mathbf{h}\,W+\mathbf{b}+\mathbf{g})", 44),
        math_mask(r"C(\mathbf{r})=\sum_{i=1}^{N}T_i\,\alpha_i\,\mathbf{c}_i", 44),
    ]


# ------------------------------------------------------------------ beat 1
def beat1(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    rgb, _, _ = G["dome1"]
    put(img, rgb[i % len(rgb)], 230, 30, 620)
    folio(d, 1)
    p, dy = reveal(j, 6)
    text(d, (W / 2, 722 + dy), "A 3D NeRF in", F("r", 36), MUTED, p, "ms")
    p, dy = reveal(j, 14)
    runs(d, W / 2, 852 + dy, [(T[0]["hb"], F("b", 124), LIME), ("  to  ", F("l", 58), WHITE), (T[3]["hb"], F("b", 124), CORAL)], p, "c")
    p, dy = reveal(j, 26)
    text(d, (W / 2, 918 + dy), "Entire Python file: code, raymarcher & weights.", F("r", 31), WHITE, p, "ms")
    p, _ = reveal(j, 40)
    text(d, (W / 2, 1012), "100% zero symmetry  \u00b7  pure NumPy  \u00b7  printable ASCII", F("mono", 16), MUTED, p, "ms")
    return img


# ------------------------------------------------------------------ beat 2
COLS, ROWS, CW, CH = 29, 22, 31, 34
GX0, GY0 = (W - COLS * CW) // 2, 226
HC, HX0, HY0 = 25, 230, 300  # heat-map cell pitch and origin
HEAT_GROUPS = [(0, 4, "output \u00d74", "\u03c3 + RGB"), (4, 5, "bias", ""), (5, 8, "input \u00d73", "x, y, z"),
               (8, 9, "bias", ""), (9, 22, "hidden 13\u00d713", "looped 8\u00d7")]


def heat_col(v: float):
    a = min(abs(v) / 1.15, 1.0)
    return dim(LIME if v > 0 else CYAN, 0.07 + 0.93 * a**1.35)


def beat2(i):
    j = max(i, 0)
    t0 = T[0]
    img = canvas()
    d = ImageDraw.Draw(img)
    folio(d, 2)
    text(d, (M, 132), f"Inside {t0['bytes']} bytes", F("b", 60), WHITE)
    x = M
    for col, n, label in [(CYAN, t0["code"], " of code"), (LIME, t0["weights"], " of learned weights")]:
        d.rectangle([x, 166, x + 12, 178], fill=col)
        x += 22
        x += runs(d, x, 180, [(f"{n} B", F("b", 23), col), (label, F("r", 23), MUTED)]) + 40

    src, w0, w1 = t0["src"], G["w0"], G["w1"]
    shown = int(len(src) * ease_out(ramp(j, 0, 22)))
    tint = ramp(j, 16, 14)
    head = (w1 - w0) * ramp(j, 28, 42)
    out = 1 - ramp(j, 85, 12)  # code fades away as the weights unpack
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
            fly = ease_io(ramp(j, 90 + 16 * r / (w1 - w0), 24))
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
    if j < 100:
        img = ImageChops.add(img, glow.filter(ImageFilter.GaussianBlur(7)).point(lambda v: int(v * 0.6)))
        d = ImageDraw.Draw(img)
    text(d, (M, 1014), f"submissions/{t0['file']}  \u00b7  the entire file, every byte", F("mono", 14), DIM, out)

    a = ramp(j, 112, 14)  # the unpacked matrix and what it renders
    if a > 0:
        text(d, (HX0, HY0 - 18), 'r_[*rb"..."].reshape(22,13)/40-2', F("mono", 14), MUTED, a)
        for r0, r1, l1, l2 in HEAT_GROUPS:
            ya, yb = HY0 + r0 * HC + 2, HY0 + r1 * HC - 3
            d.line([(HX0 - 12, ya), (HX0 - 12, yb)], fill=dim(DIM, a))
            ym = (ya + yb) / 2
            if l2:
                text(d, (HX0 - 24, ym - 3), l1, F("mono", 13), MUTED, a, "rs")
                text(d, (HX0 - 24, ym + 14), l2, F("mono", 12), DIM, a, "rs")
            else:
                text(d, (HX0 - 24, ym + 4), l1, F("mono", 13), MUTED, a, "rs")
        rgb, _, _ = G["dome5"][0]
        put(img, rgb[i % len(rgb)], 640, HY0 + 275 - 178, 356, a)
        arrow(img, HX0 + 13 * HC + 26, HY0 + 275, HX0 + 13 * HC + 78, MUTED, ramp(j, 118, 10))
    p, dy = reveal(j, 122)
    if p > 0:
        f1, f2 = F("b", 29), F("r", 29)
        parts = [(f"{t0['weights']} ASCII bytes", f1, LIME), ("        ", f2, WHITE), ("9-layer 3D neural field", f2, WHITE),
                 (f"  ({t0['psnr']:.2f} dB)", f2, MUTED)]
        total = sum(f.getlength(s) for s, f, _ in parts)
        x0 = W / 2 - total / 2
        runs(d, x0, 938 + dy, parts, p)
        ax = x0 + f1.getlength(parts[0][0])
        arrow(img, ax + 16, 928 + dy, ax + f2.getlength(parts[1][0]) - 16, WHITE, p, 2.2, 9)
    return img


# ------------------------------------------------------------------ beat 3
TOK = re.compile(r"(q\[[^\]]*\])|\b(def|for|in|return)\b|\b(sin|exp|array|clip)\b|(\d*\.?\d+j?)|(\s+)|(.)")
T_FAR, T_NEAR = 5.8, 2.3


def march_frame(tau: float) -> np.ndarray:
    """Composite only the samples at depth >= tau (back to front), plus a faint glow on the slice being added."""
    mask, t, s, alpha, rgb = G["march"]
    inc = np.clip((t - tau) / s[:, None] + 0.5, 0, 1)
    wts = -np.diff(np.cumprod(1.0 - alpha * inc, -1), 1, -1, 1)
    col = (wts[:, :, None] * rgb).sum(1)
    if tau > T_NEAR + 0.05:
        band = np.clip(1 - np.abs(t - tau) / 0.07, 0, 1)
        col = col + (wts * band).sum(1)[:, None] * (np.array(CYAN, "f") / 255) * 0.9
    out = np.zeros((10000, 3), "f")
    out[mask] = col
    return (np.clip(out, 0, 1).reshape(100, 100, 3) * 255).astype(np.uint8)


def code_line(d, x, y, s, font, a, lit):
    adv = font.getlength("M")
    col_i = 0
    for m in TOK.finditer(s):
        tok = m.group(0)
        c = LIME if m.group(1) else CYAN if m.group(2) else WHITE if m.group(3) else INK
        if not m.group(5):
            text(d, (x + col_i * adv, y), tok, font, c, a * (0.42 + 0.58 * lit))
        col_i += len(tok)


def beat3(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    folio(d, 3)
    text(d, (M, 132), "How 10 lines render 3D", F("b", 60), WHITE)

    sweep = ease_io(ramp(j, 14, 112))
    tau = T_FAR - (T_FAR - T_NEAR) * sweep
    RX, RY, RS = M, 176, 440
    put(img, march_frame(tau), RX, RY, RS)
    ty = RY + RS + 30
    d.line([(RX, ty), (RX + RS, ty)], fill=DIM)
    mx = RX + RS * sweep
    d.line([(mx, ty - 7), (mx, ty + 7)], fill=WHITE, width=2)
    text(d, (min(max(mx, RX + 34), RX + RS - 34), ty - 14), f"t = {tau:.2f}", F("mono", 15), WHITE, 1, "ms")
    text(d, (RX, ty + 24), f"far {T_FAR}", F("mono", 13), MUTED)
    text(d, (RX + RS, ty + 24), f"{T_NEAR} near", F("mono", 13), MUTED, 1, "rs")
    text(d, (RX + RS / 2, ty + 24), "64 samples per ray", F("mono", 13), DIM, 1, "ms")
    text(d, (RX, ty + 46), f"{T[3]['file']}  \u00b7  {T[3]['hb']}, rendered slice by slice", F("mono", 13), DIM)

    stage = [ramp(j, 16, 10) * (1 - ramp(j, 60, 10)), ramp(j, 60, 10) * (1 - ramp(j, 104, 10)), ramp(j, 104, 10)]
    seen = [ramp(j, 16, 12), ramp(j, 60, 12), ramp(j, 104, 12)]
    labels = ["a point on the ray", "weight-tied SIREN, looped 8\u00d7", "volume rendering"]
    ex = 596
    for k, ey in enumerate([212, 356, 484]):
        text(d, (ex, ey), labels[k], F("mono", 13), mix(DIM, MUTED, stage[k]), seen[k])
        put_mask(img, G["eq"][k], ex - 4, ey + 18, mix(MUTED, WHITE, stage[k]), seen[k])

    lines = T[0]["src"].split("\n")[3:]
    fm = F("mono", 20)
    cy = 772
    a = ramp(j, 6, 12)
    text(d, (M, cy - 6), f"{T[0]['file']}  \u00b7  the whole renderer: 7 of its 10 lines", F("mono", 13), DIM, a)
    for k, s in enumerate(lines):
        lit = stage[min(max(k - 1, 0) // 2, 2)] if k else 0.0
        y = cy + 34 + k * 31
        if lit > 0.02:
            d.rectangle([M - 16, y - 19, M - 14, y + 6], fill=dim(LIME, lit))
        code_line(d, M, y, s, fm, ramp(j, 8 + 2 * k, 12), lit)
    return img


# ------------------------------------------------------------------ beat 4
def beat4(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    folio(d, 4, 1.0, 63)
    text(d, (63, 132), "True linear scale", F("b", 60), WHITE)
    text(d, (63, 168), "1 px\u00b2 = 10 bytes. No log tricks.", F("mono", 16), MUTED)

    x0, y0, fw, fh = 63, 196, 954, 500
    x1, y1 = x0 + fw, y0 + fh
    cw = int(fw * ease_out(ramp(j, 0, 26)))
    tw = int(round(TINY_NERF_B / B_PER_PX2 / fh))
    ctw = int(tw * ease_out(ramp(j, 8, 26)))
    if ctw > 2:
        d.rectangle([x0, y0, x0 + ctw, y1], fill=dim(CYAN, 0.035))
    for gx in range(x0 + 100, x0 + cw, 100):
        d.line([(gx, y0), (gx, y1)], fill=dim(VIOLET, 0.13))
    if cw > 2:
        for gy in range(y0 + 100, y1, 100):
            d.line([(x0, gy), (x0 + cw, gy)], fill=dim(VIOLET, 0.13))
        d.rectangle([x0, y0, x0 + cw, y1], outline=dim(VIOLET, 0.75))
    if ctw > 2:
        d.rectangle([x0, y0, x0 + ctw, y1], outline=dim(CYAN, 0.8))
    a = ramp(j, 20, 12)
    text(d, (x1 - 18, y0 + 36), "Full NeRF (ECCV 2020)", F("b", 21), VIOLET, a, "rs")
    text(d, (x1 - 18, y0 + 58), f"{FULL_NERF_B:,} B  \u00b7  weights alone", F("mono", 13), mix(VIOLET, MUTED, 0.5), a, "rs")
    text(d, (x1 - 18, y0 + 78), "grid cell = 100 KB", F("mono", 12), DIM, a, "rs")
    a = ramp(j, 26, 12)
    text(d, (x0 + 18, y0 + 36), "tiny_nerf", F("b", 21), CYAN, a)
    text(d, (x0 + 18, y0 + 58), f"{TINY_NERF_B:,} B  \u00b7  weights alone", F("mono", 13), mix(CYAN, MUTED, 0.5), a)

    # true-area corner: one raw image and all four files, nested at the bottom-left
    ax, ay = x0 + 8, y1 - 8
    side = lambda b: math.sqrt(b / B_PER_PX2)  # noqa: E731
    rs = side(RAW_IMG_B)
    pop = ease_out(ramp(j, 28, 14))
    if pop > 0:
        box = (ax - 30, int(ay - rs) - 30, int(ax + rs) + 30, ay + 30)
        layer = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), BLACK)
        ld = ImageDraw.Draw(layer)
        ly = ay - box[1]
        for t in reversed(T):
            s = side(t["bytes"]) * pop
            ld.rectangle([30, ly - s, 30 + s, ly], fill=t["col"])
        pulse = 0.55 + 0.25 * math.sin(j * 0.22)
        gl = layer.filter(ImageFilter.GaussianBlur(9)).point(lambda v: int(v * pulse))
        img.paste(ImageChops.add(img.crop(box), gl), box)
        d = ImageDraw.Draw(img)
        for t in reversed(T):
            s = side(t["bytes"]) * pop
            d.rectangle([ax, ay - s, ax + s, ay], fill=t["col"])
        dashed_rect(d, [ax, ay - rs, ax + rs, ay], dim(WHITE, 0.8 * pop), 4, 3)
    text(d, (x0, y1 + 24), f"\u2191 this {rs:.0f} px corner: 1 raw image (30 KB) + all four smolNeRF files, code + weights",
         F("mono", 13), MUTED, ramp(j, 34, 12))

    # 5.5x linear magnifier
    zp = ease_out(ramp(j, 40, 38))
    if zp > 0.01:
        MAG, LS = 5.5, 330
        lx0, ly0 = x1 - 24 - LS, y1 - 24 - LS
        cx0 = ax + (lx0 - ax) * zp
        cy0 = (ay - rs) + (ly0 - (ay - rs)) * zp
        cs = rs + (LS - rs) * zp
        cx1, cy1 = cx0 + cs, cy0 + cs
        aa_shape(img, [(ax + rs, ay - rs), (cx0, cy0), (cx0, cy1), (ax + rs, ay)], WHITE, 0.05 * zp)
        aa_line(img, (ax + rs, ay - rs), (cx0, cy0), WHITE, 0.32 * zp, 1.2)
        aa_line(img, (ax + rs, ay), (cx0, cy1), WHITE, 0.32 * zp, 1.2)
        d = ImageDraw.Draw(img)
        d.rectangle([cx0, cy0, cx1, cy1], fill=(5, 6, 9), outline=dim(WHITE, 0.6))
        la = ramp(j, 72, 18)
        if la > 0:
            text(d, (cx0, cy0 - 10), "5.5\u00d7 linear zoom", F("mono", 13), MUTED, la)
            bx, by = cx0 + 14, cy1 - 14
            m_raw = MAG * rs
            dashed_rect(d, [bx, by - m_raw, bx + m_raw, by], dim(WHITE, 0.7 * la), 7, 5)
            text(d, (bx + 8, by - m_raw + 20), "1 raw image  \u00b7  30 KB", F("mono", 12), dim(WHITE, 0.85), la)
            st, sp, c9, c6 = T[3], T[2], T[1], T[0]
            ms = MAG * side(st["bytes"])
            d.rectangle([bx, by - ms, bx + ms, by], fill=dim(st["col"], 0.20 * la), outline=dim(st["col"], la))
            runs(d, bx + 10, by - ms + 25, [(st["hb"], F("b", 16), st["col"]), (f"  \u00b7  {st['psnr']:.2f} dB", F("r", 16), WHITE)], la)
            mp = MAG * side(G["mean_png"])
            dashed_rect(d, [bx, by - mp, bx + mp, by], dim(MUTED, la), 4, 3)
            text(d, (bx + 10, by - mp - 9), f"1 PNG  \u00b7  {hb(G['mean_png'])}", F("mono", 12), MUTED, la)
            mg = MAG * side(sp["bytes"])
            d.rectangle([bx, by - mg, bx + mg, by], fill=dim(sp["col"], 0.22 * la), outline=dim(sp["col"], la))
            runs(d, bx + 10, by - mg + 24, [(sp["hb"], F("b", 15), sp["col"]), (f"  \u00b7  {sp['psnr']:.2f} dB", F("r", 15), WHITE)], la)
            m9 = MAG * side(c9["bytes"])
            m6 = MAG * side(c6["bytes"])
            d.rectangle([bx, by - m9, bx + m9, by], fill=dim(c9["col"], la))
            d.rectangle([bx, by - m6, bx + m6, by], fill=dim(c6["col"], la))
            text(d, (bx + 10, by - m9 - 30), f"{c9['hb']}  \u00b7  {c9['psnr']:.2f} dB", F("b", 13), c9["col"], la)
            text(d, (bx + 10, by - m9 - 11), f"{c6['hb']}  \u00b7  {c6['psnr']:.2f} dB", F("b", 13), c6["col"], la)

    # linear bars, 100% = tiny_nerf weights alone
    bx0, bw = 310, 450
    a = ramp(j, 58, 12)
    text(d, (63, 770), "linear bars  \u00b7  100% = tiny_nerf weights alone", F("mono", 13), DIM, a)
    rows = [("tiny_nerf", "weights alone", TINY_NERF_B, CYAN)] + [(t["hb"], "code + weights", t["bytes"], t["col"]) for t in reversed(T)]
    for k, (label, kind, b, col) in enumerate(rows):
        y = 802 + k * 34
        a = ramp(j, 60 + 5 * k, 12)
        grow = ease_out(ramp(j, 62 + 5 * k, 30))
        text(d, (63, y + 5), label, F("b", 18), col, a)
        text(d, (178, y + 4), kind, F("mono", 12), MUTED, a)
        d.line([(bx0, y), (bx0 + bw, y)], fill=dim(WHITE, 0.10 * a))
        true_w = bw * b / TINY_NERF_B
        wpx = true_w * grow
        if wpx >= 1:
            d.rectangle([bx0, y - 4, bx0 + wpx, y + 4], fill=dim(col, a))
        else:
            d.rectangle([bx0, y - 4, bx0, y + 4], fill=dim(col, a * max(0.45, true_w)))
        if k == 0:
            note = f"{b / 1e6:.2f} MB  \u00b7  100%"
        else:
            size = f"{b / TINY_NERF_B * 100:.2f}%" if true_w >= 1 else f"{true_w:.2f} px"
            note = f"{size}  \u00b7  {TINY_NERF_B / b:,.0f}\u00d7 smaller"
        text(d, (bx0 + bw + 16, y + 5), note, F("mono", 13), col if k else MUTED, a)
    p, dy = reveal(j, 104)
    runs(d, 63, 1008 + dy, [(f"{T[0]['hb']} is ", F("r", 26), WHITE), (f"{FULL_NERF_B / T[0]['bytes']:,.0f}\u00d7", F("b", 26), LIME),
                            (" smaller than Full NeRF weights alone.", F("r", 26), WHITE)], p)
    return img


# ------------------------------------------------------------------ beat 5
def beat5(i):
    j = max(i, 0)
    img = canvas()
    d = ImageDraw.Draw(img)
    folio(d, 5)
    text(d, (M, 124), "Four files, one scene", F("b", 52), WHITE)
    _, az, el = G["dome5"][0]
    k = i % len(az)
    text(d, (W - M, 124), f"AZ {az[k]:5.1f}\u00b0   EL {el[k]:4.1f}\u00b0", F("mono", 16), MUTED, 1, "rs")
    S = 350
    for n, t in enumerate(T):
        cx = 150 + (n % 2) * (S + 80)
        cy = 150 + (n // 2) * 432
        a = ramp(j, 2 * n, 10) if i >= 0 else 1.0
        put(img, G["dome5"][n][0][k], cx, cy, S, a)
        mid = cx + S / 2
        runs(d, mid, cy + S + 30, [(f"{t['bytes']:,} B", F("b", 25), t["col"]), ("   \u00b7   ", F("r", 25), DIM), (f"{t['psnr']:.2f} dB", F("r", 25), WHITE)], a, "c")
        text(d, (mid, cy + S + 56), f"{t['code']:,} code + {t['weights']:,} weights  \u00b7  {FULL_NERF_B / t['bytes']:,.0f}\u00d7 < Full NeRF",
             F("mono", 13), MUTED, a, "ms")
    return img


# ------------------------------------------------------------------ beat 6
def views_card(j):
    img = canvas()
    d = ImageDraw.Draw(img)
    st = T[3]
    folio(d, 6)
    text(d, (M, 132), "Six held-out views", F("b", 60), WHITE)
    text(d, (M, 172), "Never seen in training. Ground truth above, one file's output below.", F("r", 23), MUTED)
    S, pitch = 140, (W - 2 * M - 140) / 5
    text(d, (M, 290), "Ground truth", F("b", 19), MUTED)
    runs(d, M, 518, [(f"{st['hb']} Studio", F("b", 19), st["col"]), ("   code + weights", F("r", 19), MUTED)])
    for k in range(6):
        x = int(round(M + k * pitch))
        a = ramp(j, 2 + 3 * k, 10)
        put(img, (np.clip(G["gt"][k], 0, 1) * 255).astype(np.uint8), x, 308, S, a)
        put(img, (st["preds"][k] * 255).astype(np.uint8), x, 536, S, a)
        c = G["poses"][k][:3, 3]
        elev = math.degrees(math.asin(float(c[2]) / float(np.linalg.norm(c))))
        text(d, (x + S / 2, 536 + S + 26), f"{st['psnrs'][k]:.2f} dB", F("mono", 15), WHITE, a, "ms")
        text(d, (x + S / 2, 536 + S + 46), f"V{100 + k} \u00b7 {elev:.0f}\u00b0", F("mono", 12), DIM, a, "ms")
    p, dy = reveal(j, 26)
    runs(d, M, 886 + dy, [(f"{st['psnr']:.2f} dB", F("b", 66), st["col"]), ("  mean", F("l", 40), WHITE)], p)
    text(d, (M, 926 + dy), f"{st['pmin']:.2f} to {st['pmax']:.2f} dB across the 6 locked test views  \u00b7  {st['bytes']:,} B total",
         F("mono", 15), MUTED, p)
    return img


def end_card(i, j):
    img = canvas()
    d = ImageDraw.Draw(img)
    rgb, _, _ = G["dome5"][3]
    put(img, rgb[(i + 40) % len(rgb)], 390, 110, 300)
    f = F("b", 128)
    left, right = T[0]["hb"], T[3]["hb"]
    gap = 150
    total = f.getlength(left) + gap + f.getlength(right)
    x = W / 2 - total / 2
    text(d, (x, 590), left, f, LIME)
    arrow(img, x + f.getlength(left) + 38, 546, x + f.getlength(left) + gap - 38, WHITE, 1, 4.0, 15)
    d = ImageDraw.Draw(img)
    text(d, (x + f.getlength(left) + gap, 590), right, f, CORAL)
    text(d, (W / 2, 668), "Entire Python file: code + weights.", F("r", 36), WHITE, 1, "ms")
    lo = TINY_NERF_B / T[3]["bytes"]
    hi = FULL_NERF_B / T[0]["bytes"]
    runs(d, W / 2, 724, [(f"{lo:,.0f}\u00d7", F("b", 27), WHITE), (" to ", F("r", 27), MUTED), (f"{hi:,.0f}\u00d7", F("b", 27), WHITE),
                         (" smaller than NeRF weights alone.", F("r", 27), MUTED)], 1, "c")
    text(d, (W / 2, 1012), "smolNeRF  \u00b7  tiny_nerf Lego 100\u00d7100  \u00b7  zero symmetry  \u00b7  NumPy only  \u00b7  printable ASCII",
         F("mono", 14), DIM, 1, "ms")
    return img


def beat6(i):
    j = max(i, 0)
    t = j - (80 - XF // 2)
    if t < 0:
        return views_card(j)
    if t >= XF:
        return end_card(i, j)
    return dissolve(views_card(j), end_card(i, j), t)


# --------------------------------------------------------------- timeline
BEATS = [(beat1, 105), (beat2, 150), (beat3, 165), (beat4, 165), (beat5, 135), (beat6, 120)]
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
    if g < 8:
        img = img.point(lambda v: int(v * (g + 1) / 9))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", help="directory for cached NeRF pre-renders")
    ap.add_argument("--stills", help="write PNG stills here instead of encoding the video")
    ap.add_argument("--frames", default="", help="comma-separated global frame numbers for --stills")
    args = ap.parse_args()
    cache = Path(args.cache) if args.cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    print("loading and verifying submissions with eval.py ...", flush=True)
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
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
               "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
               "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for g in range(TOTAL):
            proc.stdin.write(frame(g).tobytes())
            if g % 60 == 0:
                print(f"  frame {g}/{TOTAL}", flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
    print(f"wrote {out}  ({TOTAL} frames, {TOTAL / FPS:.1f} s, {out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
