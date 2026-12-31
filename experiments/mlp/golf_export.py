#!/usr/bin/env python3
"""Ultra-compact quantization, encoding, discrete polishing, and submission exporter
for smolNeRF coordinate MLPs (SIREN & shared-weight SIREN).
"""
import argparse
import math
import subprocess
import numpy as np
import torch
import torch.nn.functional as F

from train_nerf import (
    BBOX_CTR, BBOX_RAD, CAM_R, TinyNeRFv2,
    load_data, precompute_rays, render_views, eval_psnr, HashCodebook
)
from pack_utils import (
    encode_rb92, encode_bigint, pack_mixed_radix,
    compute_entropy_bytes, fmt_float
)


def fold_input_layer(W0, b0, w0, sym="abs", norm="tight"):
    """Fold bbox normalization (and 2*|x|-1 for sym=abs) AND w0 into W0, b0.
    So at runtime we only need:
      x[:,:,0] = abs(x[:,:,0])   (if sym == "abs")
      h = sin(x @ W0_f + b0_f)
    """
    W0 = W0.astype(np.float64).copy()
    b0 = b0.astype(np.float64).copy()
    if norm == "tight":
        c = BBOX_CTR.astype(np.float64)
        r = BBOX_RAD.astype(np.float64)
    elif norm == "cube":
        c = np.zeros(3, dtype=np.float64)
        r = np.array([1.2, 1.2, 1.2], dtype=np.float64)
    else:
        c = np.zeros(3, dtype=np.float64)
        r = np.ones(3, dtype=np.float64)

    if sym == "abs":
        # x_n[0] = 2 * |x[0]| / r[0] - 1  (note c[0] = 0.0!)
        # x_n[1] = (x[1] - c[1]) / r[1]
        # x_n[2] = (x[2] - c[2]) / r[2]
        assert abs(c[0]) < 1e-6, "fold assumes BBOX_CTR[0] == 0"
        s = np.array([2.0 / r[0], 1.0 / r[1], 1.0 / r[2]], dtype=np.float64)
        shift = np.array([-1.0, -c[1] / r[1], -c[2] / r[2]], dtype=np.float64)
    else:
        s = 1.0 / r
        shift = -c / r

    W0_f = W0 * s[:, None] * w0
    b0_f = (b0 + shift @ W0) * w0
    return W0_f.astype(np.float32), b0_f.astype(np.float32)


def extract_folded_mlp(ck):
    """Extract list of (W, b) tensors + optional sun_w with w0 & bbox norm folded in."""
    args = ck["args"]
    st = ck["state"]
    arch = args["arch"]
    w0 = float(st["w0"].item()) if "w0" in st else float(args["w0"])
    sym = args["sym"]
    norm = args["norm"]
    sun = args["sun"]
    L = args["L"]
    H = args["H"]

    if arch == "mlp":
        ws = [st[f"ws.{i}"].numpy().astype(np.float32) for i in range(L + 1)]
        bs = [st[f"bs.{i}"].numpy().astype(np.float32) for i in range(L + 1)]
        ws[0], bs[0] = fold_input_layer(ws[0], bs[0], w0, sym, norm)
        for i in range(1, L):
            ws[i] = ws[i] * w0
            bs[i] = bs[i] * w0
        # Output layer is linear (no sin(w0*...) on last layer!)
        sun_w = st["sun_w"].numpy().astype(np.float32) if sun != "none" else None
        return {
            "arch": "mlp", "H": H, "L": L, "ws": ws, "bs": bs,
            "sun": sun, "sun_w": sun_w, "sym": sym, "N": args["N"],
            "near": args["near"], "far": args["far"],
            "sigma_act": args["sigma_act"], "color_act": args["color_act"],
            "w0": w0,
        }
    elif arch == "shared_w_nob":
        wi, bi = fold_input_layer(st["wi"].numpy(), st["bi"].numpy(), w0, sym, norm)
        wh = st["wh"].numpy().astype(np.float32) * w0
        bh = st["bh"].numpy().astype(np.float32) * w0
        wo = st["wo"].numpy().astype(np.float32)
        bo = st["bo"].numpy().astype(np.float32)
        sun_w = st["sun_w"].numpy().astype(np.float32) if sun != "none" else None
        return {
            "arch": "shared_w_nob", "H": H, "L": L,
            "ws": [wi, wh, wo], "bs": [bi, bh, bo],
            "sun": sun, "sun_w": sun_w, "sym": sym, "N": args["N"],
            "near": args["near"], "far": args["far"],
            "sigma_act": args["sigma_act"], "color_act": args["color_act"],
            "w0": w0,
        }
    else:
        raise ValueError(f"Unsupported arch for export: {arch}")


def render_numpy_mlp(m, poses, focal):
    """Exact reference NumPy renderer matching exported submission."""
    N = m["N"]
    k = np.arange(10000, dtype=np.float32)
    t = np.linspace(m["near"], m["far"], N, dtype=np.float32)[:, None, None]
    preds = []
    for p in poses:
        d = np.stack([k % 100 - 50, 50 - k // 100, np.full(10000, -focal, np.float32)], -1) @ p[:3, :3].T / focal
        x = p[:3, 3] + d * t
        if m["sym"] == "abs":
            x = x.copy()
            x[:, :, 0] = np.abs(x[:, :, 0])
        if m["arch"] == "mlp":
            h = np.sin(x @ m["ws"][0] + m["bs"][0])
            for i in range(1, m["L"]):
                h = np.sin(h @ m["ws"][i] + m["bs"][i])
            o = h @ m["ws"][-1] + m["bs"][-1]
        elif m["arch"] == "shared_w_nob":
            h = np.sin(x @ m["ws"][0] + m["bs"][0])
            for _ in range(m["L"] - 1):
                h = np.sin(h @ m["ws"][1] + m["bs"][1])
            o = h @ m["ws"][2] + m["bs"][2]
        if m["sigma_act"] == "sigmoid" and m["color_act"] == "sigmoid":
            z = 1.0 / (1.0 + np.exp(-np.clip(o, -30, 30)))
            w = -np.diff(np.cumprod(1.0 - z[..., 0], 0), 1, 0, 1)
            rgb = (w[..., None] * z[..., 1:]).sum(0).reshape(100, 100, 3)
        elif m["sigma_act"] == "softplus":
            s = np.logaddexp(0.0, o[..., 0])
            w = -np.diff(np.exp(-np.cumsum(s, 0)), 1, 0, 1)
            c = 1.0 / (1.0 + np.exp(-np.clip(o[..., 1:], -30, 30))) if m["color_act"] == "sigmoid" else np.clip(o[..., 1:], 0, 1)
            rgb = (w[..., None] * c).sum(0).reshape(100, 100, 3)
        elif m["sigma_act"] == "exp":
            s = np.exp(np.clip(o[..., 0], -10, 5))
            w = -np.diff(np.exp(-np.cumsum(s, 0)), 1, 0, 1)
            c = 1.0 / (1.0 + np.exp(-np.clip(o[..., 1:], -30, 30))) if m["color_act"] == "sigmoid" else np.clip(o[..., 1:], 0, 1)
            rgb = (w[..., None] * c).sum(0).reshape(100, 100, 3)
        if m["sun"] == "scalar" and m["sun_w"] is not None:
            mod = 1.0 + float((p[:3, 3] / CAM_R) @ m["sun_w"])
            rgb = rgb * mod
        elif m["sun"] == "rgb" and m["sun_w"] is not None:
            mod = 1.0 + (p[:3, 3] / CAM_R) @ m["sun_w"]
            rgb = rgb * mod
        preds.append(np.clip(rgb, 0.0, 1.0))
    return np.stack(preds, 0)


def np_psnr(preds, gt):
    mse = ((np.clip(preds, 0.0, 1.0) - gt) ** 2).mean(axis=(1, 2, 3))
    p = -10.0 * np.log10(np.maximum(mse, 1e-10))
    return float(p.mean()), float(p.min()), float(p.max())


def quantize_array_uniform(arr, levels, clip_scale=1.0):
    """Symmetric uniform quantization returning (int_codes [0..levels-1], float_scale, dequant_arr)."""
    s = float(np.abs(arr).max()) * clip_scale
    s = max(s, 1e-6)
    half = (levels - 1) / 2.0
    if levels % 2 == 1:
        q = np.clip(np.round(arr / s * half), -half, half)
        codes = (q + half).astype(np.int64)
        deq = (codes - half) / half * s
    else:
        q = np.clip(np.round(arr / s * half - 0.5) + 0.5, -half, half)
        codes = np.round(q + half).astype(np.int64)
        deq = (codes - half) / half * s
    return codes, s, deq.astype(np.float32)


def pack_flat_params(m):
    parts = []
    meta = []
    for i, (w, b) in enumerate(zip(m["ws"], m["bs"])):
        parts.append(w.reshape(-1))
        meta.append(("w", i, w.shape, w.size))
        parts.append(b.reshape(-1))
        meta.append(("b", i, b.shape, b.size))
    return np.concatenate(parts, 0), meta


def unpack_flat_params(m_template, flat):
    m = dict(m_template)
    m["ws"] = [w.copy() for w in m_template["ws"]]
    m["bs"] = [b.copy() for b in m_template["bs"]]
    idx = 0
    for i in range(len(m["ws"])):
        n = m["ws"][i].size
        m["ws"][i] = flat[idx:idx+n].reshape(m["ws"][i].shape).astype(np.float32)
        idx += n
        nb = m["bs"][i].size
        m["bs"][i] = flat[idx:idx+nb].reshape(m["bs"][i].shape).astype(np.float32)
        idx += nb
    return m


def eval_quant_schemes(m, va_imgs, va_poses, focal):
    flat, meta = pack_flat_params(m)
    P = len(flat)
    base_preds = render_numpy_mlp(m, va_poses, focal)
    bm, bmin, bmax = np_psnr(base_preds, va_imgs)
    print(f"FP32  ({P} params): {bm:.3f} dB (min {bmin:.2f}, max {bmax:.2f})")

    # Per-layer uniform quant (1 scale per tensor)
    def test_per_layer(lv, name, bpp_est):
        m_q = dict(m)
        m_q["ws"] = []
        m_q["bs"] = []
        total_ent = 0.0
        for i, (w, b) in enumerate(zip(m["ws"], m["bs"])):
            lvw = lv[i] if isinstance(lv, (list, tuple)) else lv
            cw, sw, dw = quantize_array_uniform(w, lvw)
            cb, sb, db = quantize_array_uniform(b, max(lvw, 16) if not isinstance(lv, (list, tuple)) else lvw)
            m_q["ws"].append(dw)
            m_q["bs"].append(db)
            total_ent += compute_entropy_bytes(cw, lvw)[0]
        preds = render_numpy_mlp(m_q, va_poses, focal)
        pm, pmin, pmax = np_psnr(preds, va_imgs)
        wbytes = P * bpp_est
        print(f"  {name:<16} ~{wbytes:5.1f} B wt (ent {total_ent:5.1f} B): {pm:.3f} dB (min {pmin:.2f}, max {pmax:.2f})")

    test_per_layer(92, "per-lyr q92", 1.000)
    test_per_layer(32, "per-lyr q32", math.log2(32) / math.log2(92))
    test_per_layer(20, "per-lyr q20", 2.0 / 3.0)
    test_per_layer(16, "per-lyr q16", math.log2(16) / math.log2(92))
    test_per_layer(9,  "per-lyr q9 ", 0.500)
    test_per_layer(8,  "per-lyr q8 ", math.log2(8) / math.log2(92))
    test_per_layer(4,  "per-lyr q4 ", 1.0 / 3.0)
    test_per_layer(3,  "per-lyr q3 ", 0.250)

    # Single global scale (shortest code!)
    for lv, name, bpp_est in [
        (92, "glob q92", 1.0),
        (32, "glob q32", math.log2(32) / math.log2(92)),
        (16, "glob q16", math.log2(16) / math.log2(92)),
        (9,  "glob q9 ", 0.5),
        (8,  "glob q8 ", math.log2(8) / math.log2(92)),
    ]:
        # Clip outliers to find best single scale
        best_p, best_c = -1, 1.0
        for cs in [1.0, 0.85, 0.7, 0.55]:
            codes, s, deq = quantize_array_uniform(flat, lv, cs)
            m_q = unpack_flat_params(m, deq)
            pm, pmin, pmax = np_psnr(render_numpy_mlp(m_q, va_poses, focal), va_imgs)
            if pm > best_p:
                best_p, best_c, best_mm = pm, cs, (pmin, pmax)
        print(f"  {name:<16} ~{P*bpp_est:5.1f} B wt (clip {best_c:.2f}): {best_p:.3f} dB (min {best_mm[0]:.2f}, max {best_mm[1]:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--val_split", type=int, default=10)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m = extract_folded_mlp(ck)
    _, _, va_imgs, va_poses, focal = load_data(args.val_split)
    eval_quant_schemes(m, va_imgs, va_poses, focal)


if __name__ == "__main__":
    main()
