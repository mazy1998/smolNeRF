#!/usr/bin/env python3
"""Strict Miles Cranmer-style verifier and leaderboard for smolNeRF submissions."""

from __future__ import annotations

import argparse
import ast
import io
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "tiny_nerf_data.npz"
SUBMISSIONS_DIR = ROOT / "submissions"
RENDERS_DIR = ROOT / "renders"

ALLOWED_ASCII = {10} | set(range(32, 127))
FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "input",
    "memoryview",
}
FORBIDDEN_ATTR_PREFIX = "__"
MAX_SEC_PER_FRAME = 10.0


def load_test_data():
    d = np.load(DATA_PATH)
    images = d["images"][100:106].astype(np.float32)
    poses = d["poses"][100:106].astype(np.float32)
    focal = float(d["focal"])
    return images, poses, focal


def single_image_refs(test_images: np.ndarray) -> tuple[int, float]:
    raw_bytes = 100 * 100 * 3
    png_sizes = []
    for im in test_images:
        buf = io.BytesIO()
        Image.fromarray((np.clip(im, 0.0, 1.0) * 255.0).astype(np.uint8)).save(buf, format="PNG")
        png_sizes.append(len(buf.getvalue()))
    return raw_bytes, float(np.mean(png_sizes))


def audit_source(path: Path) -> tuple[bytes, str]:
    raw = path.read_bytes()
    bad = [(i, b) for i, b in enumerate(raw) if b not in ALLOWED_ASCII]
    if bad:
        i, b = bad[0]
        raise ValueError(f"Non-printable-ASCII byte {b} (0x{b:02x}) at offset {i}")
    src = raw.decode("ascii")
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as e:
        raise ValueError(f"SyntaxError: {e}") from e

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root != "numpy":
                    raise ValueError(f"Forbidden import: {alias.name} (only numpy allowed)")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if node.level != 0 or mod != "numpy":
                raise ValueError(f"Forbidden import-from: {node.module} (only numpy allowed)")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise ValueError(f"Forbidden builtin/name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith(FORBIDDEN_ATTR_PREFIX):
            raise ValueError(f"Forbidden dunder attribute access: {node.attr}")
    return raw, src


def load_renderer(src: str, path: Path):
    ns: dict = {"__name__": "submission"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(src, str(path), "exec"), ns)
    if "r" not in ns or not callable(ns["r"]):
        raise ValueError("Submission must define callable r(p, f)")
    return ns["r"]


def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((np.clip(pred, 0.0, 1.0) - gt) ** 2))
    if mse <= 0.0:
        return 99.99
    return -10.0 * math.log10(mse)


def pose_spherical(theta_deg: float, phi_deg: float, radius: float) -> np.ndarray:
    """OpenGL camera-to-world pose matching tiny_nerf_data.npz convention."""
    trans_t = lambda t: np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, t], [0, 0, 0, 1]], dtype=np.float32
    )
    rot_phi = lambda phi: np.array(
        [
            [1, 0, 0, 0],
            [0, np.cos(phi), -np.sin(phi), 0],
            [0, np.sin(phi), np.cos(phi), 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    rot_theta = lambda th: np.array(
        [
            [np.cos(th), 0, -np.sin(th), 0],
            [0, 1, 0, 0],
            [np.sin(th), 0, np.cos(th), 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    c2w = trans_t(radius)
    c2w = rot_phi(phi_deg / 180.0 * np.pi) @ c2w
    c2w = rot_theta(theta_deg / 180.0 * np.pi) @ c2w
    c2w = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32) @ c2w
    return c2w


def evaluate_submission(path: Path, test_images: np.ndarray, test_poses: np.ndarray, focal: float, do_render: bool = False) -> dict:
    raw, src = audit_source(path)
    nbytes = len(raw)
    fn = load_renderer(src, path)

    preds = []
    psnrs = []
    times = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(len(test_poses)):
            t0 = time.perf_counter()
            out = fn(test_poses[i].copy(), float(focal))
            dt = time.perf_counter() - t0
            arr = np.asarray(out, dtype=np.float32)
            if arr.shape != (100, 100, 3):
                raise ValueError(f"Output shape {arr.shape} != (100, 100, 3) on view {100+i}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite output values on view {100+i}")
            if dt > MAX_SEC_PER_FRAME:
                raise ValueError(f"Render too slow: {dt:.2f}s > {MAX_SEC_PER_FRAME:.1f}s limit")
            preds.append(np.clip(arr, 0.0, 1.0))
            psnrs.append(compute_psnr(arr, test_images[i]))
            times.append(dt * 1000.0)

    res = {
        "path": path,
        "name": path.stem,
        "bytes": nbytes,
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_min": float(np.min(psnrs)),
        "psnr_max": float(np.max(psnrs)),
        "psnrs": psnrs,
        "ms_mean": float(np.mean(times)),
        "preds": preds,
    }

    if do_render:
        render_artifacts(res, fn, test_images, focal)

    return res


def render_artifacts(res: dict, fn, test_images: np.ndarray, focal: float) -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    stem = res["name"]

    # 1. 2x6 GT vs Pred comparison grid for all 6 held-out views
    pad = 4
    header = 24
    cell = 100
    w = 6 * cell + 7 * pad
    h = 2 * cell + 3 * pad + header
    canvas = Image.new("RGB", (w, h), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 6),
        f"{stem} | {res['bytes']} B | mean PSNR {res['psnr_mean']:.2f} dB (min {res['psnr_min']:.2f}, max {res['psnr_max']:.2f})",
        fill=(240, 240, 240),
    )
    for i in range(6):
        x = pad + i * (cell + pad)
        gt_im = Image.fromarray((np.clip(test_images[i], 0, 1) * 255).astype(np.uint8))
        pr_im = Image.fromarray((np.clip(res["preds"][i], 0, 1) * 255).astype(np.uint8))
        canvas.paste(gt_im, (x, header + pad))
        canvas.paste(pr_im, (x, header + 2 * pad + cell))
        draw.text((x + 3, header + pad + 2), f"GT {100+i}", fill=(255, 255, 180))
        draw.text((x + 3, header + 2 * pad + cell + 2), f"{res['psnrs'][i]:.1f}dB", fill=(160, 255, 180))
    cmp_path = RENDERS_DIR / f"{stem}_compare.png"
    canvas.save(cmp_path)

    # 2. 12-view 360-degree turntable contact sheet (elevation -30 deg in OpenGL rot_phi -> +30 deg above XY plane)
    frames_12 = []
    radius = 4.0311284
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(36):
            th = k * 10.0
            pose = pose_spherical(th, -30.0, radius)
            out = np.clip(np.asarray(fn(pose, float(focal)), dtype=np.float32), 0.0, 1.0)
            im = Image.fromarray((out * 255).astype(np.uint8))
            if k % 3 == 0:
                frames_12.append((th, im))
            if k == 0:
                gif_frames = [im]
            else:
                gif_frames.append(im)

    cols, rows = 6, 2
    tw = cols * cell + (cols + 1) * pad
    th_h = rows * cell + (rows + 1) * pad + header
    sheet = Image.new("RGB", (tw, th_h), (20, 20, 24))
    sdraw = ImageDraw.Draw(sheet)
    sdraw.text((pad, 6), f"{stem} | {res['bytes']} B | 360 deg Turntable (elev 30 deg, r={radius:.2f})", fill=(240, 240, 240))
    for idx, (ang, im) in enumerate(frames_12):
        cx = idx % cols
        cy = idx // cols
        x = pad + cx * (cell + pad)
        y = header + pad + cy * (cell + pad)
        sheet.paste(im, (x, y))
        sdraw.text((x + 3, y + 2), f"{int(ang)}deg", fill=(200, 230, 255))
    sheet_path = RENDERS_DIR / f"{stem}_turntable.png"
    sheet.save(sheet_path)

    gif_path = RENDERS_DIR / f"{stem}_turntable.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=90, loop=0)

    print(f"  Rendered: {cmp_path}")
    print(f"  Rendered: {sheet_path}")
    print(f"  Rendered: {gif_path}")


def compute_pareto(results: list[dict]) -> list[dict]:
    sorted_r = sorted(results, key=lambda x: (x["bytes"], -x["psnr_mean"]))
    best_psnr = -1e9
    pareto = []
    for r in sorted_r:
        if r["psnr_mean"] > best_psnr:
            pareto.append(r)
            best_psnr = r["psnr_mean"]
    return pareto


def print_leaderboard(test_images: np.ndarray, test_poses: np.ndarray, focal: float) -> None:
    files = sorted(SUBMISSIONS_DIR.glob("*.py"))
    raw_bytes, mean_png = single_image_refs(test_images)
    print(f"Reference: raw 100x100x3 image = {raw_bytes:,} B | mean test PNG = {mean_png:,.0f} B")
    if not files:
        print("No submissions found in submissions/.")
        return

    valid = []
    invalid = []
    for f in files:
        try:
            r = evaluate_submission(f, test_images, test_poses, focal, do_render=False)
            valid.append(r)
        except Exception as e:
            invalid.append((f.name, str(e)))

    pareto_names = {r["name"] for r in compute_pareto(valid)}
    valid.sort(key=lambda x: (x["bytes"], -x["psnr_mean"]))

    print(f"\n{'Submission':<32} {'Bytes':>7} {'Mean dB':>8} {'Min dB':>7} {'Max dB':>7} {'ms/fr':>7} {'Flags':<12}")
    print("-" * 88)
    for r in valid:
        flags = []
        if r["name"] in pareto_names:
            flags.append("PARETO")
        if r["psnr_mean"] >= 22.0:
            flags.append(">=22")
        elif r["psnr_mean"] >= 20.0:
            flags.append(">=20")
        print(
            f"{r['name']:<32} {r['bytes']:>7} {r['psnr_mean']:>8.2f} {r['psnr_min']:>7.2f} {r['psnr_max']:>7.2f} {r['ms_mean']:>7.1f} {','.join(flags):<12}"
        )

    c20 = [r for r in valid if r["psnr_mean"] >= 20.0]
    c22 = [r for r in valid if r["psnr_mean"] >= 22.0]
    print("\nChampions:")
    if c20:
        w = min(c20, key=lambda x: x["bytes"])
        print(f"  >= 20.0 dB champion: {w['name']} ({w['bytes']} B, {w['psnr_mean']:.2f} dB, {w['bytes']/raw_bytes*100:.2f}% of 1 raw img, {w['bytes']/mean_png*100:.2f}% of 1 PNG)")
    else:
        print("  >= 20.0 dB champion: NONE yet")
    if c22:
        w = min(c22, key=lambda x: x["bytes"])
        print(f"  >= 22.0 dB champion: {w['name']} ({w['bytes']} B, {w['psnr_mean']:.2f} dB, {w['bytes']/raw_bytes*100:.2f}% of 1 raw img, {w['bytes']/mean_png*100:.2f}% of 1 PNG)")
    else:
        print("  >= 22.0 dB champion: NONE yet")

    if invalid:
        print(f"\nInvalid submissions ({len(invalid)}):")
        for name, err in invalid:
            print(f"  REJECTED {name}: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", nargs="?", help="Path to submission .py file")
    ap.add_argument("--render", action="store_true", help="Save comparison, turntable sheet, and GIF")
    ap.add_argument("--leaderboard", action="store_true", help="Evaluate all submissions/*.py")
    args = ap.parse_args()

    test_images, test_poses, focal = load_test_data()

    if args.leaderboard:
        print_leaderboard(test_images, test_poses, focal)
        return
    if not args.submission:
        ap.error("Provide a submission path or --leaderboard")

    path = Path(args.submission).resolve()
    res = evaluate_submission(path, test_images, test_poses, focal, do_render=args.render)
    raw_bytes, mean_png = single_image_refs(test_images)
    print(f"PASS {res['name']}")
    print(f"  bytes     : {res['bytes']} B ({res['bytes']/raw_bytes*100:.2f}% of 1 raw img, {res['bytes']/mean_png*100:.2f}% of 1 mean PNG)")
    print(f"  PSNR mean : {res['psnr_mean']:.3f} dB  (min {res['psnr_min']:.3f}, max {res['psnr_max']:.3f})")
    print(f"  per-view  : {[round(x, 2) for x in res['psnrs']]}")
    print(f"  render    : {res['ms_mean']:.1f} ms/frame")


if __name__ == "__main__":
    main()
