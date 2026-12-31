#!/usr/bin/env python3
"""Round 5 Fast CPU Diagnostics (STRICTLY reads data/train_data.npz, never tiny_nerf_data.npz)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "r4_arch"))
import rans95 as RC
import train_r4 as T4


def entropy_bytes(q: np.ndarray, levels: int = 49) -> tuple[float, float]:
    h = np.bincount(q.ravel(), minlength=levels).astype(np.float64)
    p = h / h.sum()
    ent = -float(np.sum(p[p > 0] * np.log2(p[p > 0])))
    return ent, len(q.ravel()) * ent / math.log2(95)


def build_gen_cdf(levels: int, tau: float, p_exp: float, edge_boost: float = 1.0, M: int = 4096):
    u = np.linspace(-1.0, 1.0, levels, dtype=np.float64)
    w = np.exp(-((u * u) / max(tau * tau, 1e-8)) ** (p_exp * 0.5))
    if edge_boost != 1.0:
        w[0] *= edge_boost
        w[-1] *= edge_boost
    rem = M - levels
    raw = w / w.sum() * rem
    F = np.floor(raw).astype(np.int64) + 1
    left = M - int(F.sum())
    if left > 0:
        F[np.argsort(-(raw - np.floor(raw)))[:left]] += 1
    C = np.zeros(levels, dtype=np.int64)
    C[1:] = np.cumsum(F[:-1])
    return F, C


def build_tail_cdf(levels: int, tau: float, p_exp: float, M: int = 4096):
    """Assign full continuous tail mass outside [-1, 1] to edge bins 0 and levels-1."""
    # Evaluate fine grid across [-3.5, 3.5] and bin clipped endpoints
    u_fine = np.linspace(-3.5, 3.5, 14001, dtype=np.float64)
    w_fine = np.exp(-((u_fine * u_fine) / max(tau * tau, 1e-8)) ** (p_exp * 0.5))
    w_fine /= w_fine.sum()
    idx = np.clip(np.round((np.clip(u_fine, -1.0, 1.0) + 1.0) * ((levels - 1) * 0.5)).astype(np.int64), 0, levels - 1)
    w = np.bincount(idx, weights=w_fine, minlength=levels)
    rem = M - levels
    raw = w / w.sum() * rem
    F = np.floor(raw).astype(np.int64) + 1
    left = M - int(F.sum())
    if left > 0:
        F[np.argsort(-(raw - np.floor(raw)))[:left]] += 1
    C = np.zeros(levels, dtype=np.int64)
    C[1:] = np.cumsum(F[:-1])
    return F, C


def quant_sym(arr: np.ndarray, levels: int, scale: float | None = None):
    w = arr.astype(np.float32)
    if scale is None:
        scale = float(max(np.abs(w).max(), 0.05) * 1.001)
    q = np.clip(np.round((np.clip(w, -scale, scale) / scale + 1.0) * ((levels - 1) * 0.5)), 0, levels - 1).astype(np.int64)
    return q, scale


@torch.no_grad()
def transmittance_thickness(ckpt_path: Path, data: dict, N: int = 128):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["final_ema_state"] if "final_ema_state" in ck else ck["state"]
    a = ck["args"]
    m = T4.R4NeRF(arch=a["arch"], H=int(a["H"]), L=int(a["L"]), w0=float(a["w0"]),
                  act=a["act"], render_head=a["render_head"], k_hid=int(a["k_hid"]),
                  k_io=int(a["k_io"]), view_mode=a["view_mode"]).cpu()
    m.load_state_dict(st); m.eval()
    beta = float(math.exp(min(float(st["log_beta"].item()), math.log(90.0))))

    d = np.load(ROOT / "data" / "train_data.npz")
    imgs = d["images"][:4].astype(np.float32)
    poses = d["poses"][:4].astype(np.float32)
    focal = float(d["focal"])
    i0, j0 = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dc = np.stack([(i0 - 49.5) / focal, -(j0 - 49.5) / focal, -np.ones_like(i0)], -1).astype(np.float32)

    dists = []
    for v in range(4):
        c2w = poses[v]
        rd = (dc @ c2w[:3, :3].T).reshape(-1, 3)
        ro = np.broadcast_to(c2w[:3, 3], rd.shape).copy()
        rgb = imgs[v].reshape(-1, 3)
        inv = 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8)
        t1 = (T4.BMIN - ro) * inv; t2 = (T4.BMAX - ro) * inv
        tn = np.maximum(np.minimum(t1, t2).max(-1), 2.3).astype(np.float32)
        tf = np.minimum(np.maximum(t1, t2).min(-1), 5.8).astype(np.float32)
        fg = (tf > tn) & (rgb.max(-1) > 0.05)
        idx = np.where(fg)[0][::4]
        ro_t = torch.from_numpy(ro[idx]); rd_t = torch.from_numpy(rd[idx])
        tn_t = torch.from_numpy(tn[idx]); tf_t = torch.from_numpy(tf[idx])
        u = (torch.arange(N, dtype=torch.float32) + 0.5) / N
        t = tn_t[:, None] + u[None, :] * (tf_t - tn_t)[:, None]
        pts = ro_t[:, None, :] + rd_t[:, None, :] * t[:, :, None]
        vn = rd_t / torch.linalg.norm(rd_t, dim=-1, keepdim=True).clamp(min=1e-6)
        v_dir = vn[:, None, :].expand(len(idx), N, 3)
        out = m.forward_field(pts, v_dir, qmode="hard")
        phi = torch.sigmoid(beta * out[..., 0])
        phi_next = torch.cat([phi[:, 1:], torch.ones_like(phi[:, :1])], dim=-1)
        alpha = ((phi - phi_next) / (phi + 1e-5)).clamp(0.0, 1.0)
        T = torch.cumprod(1.0 - alpha, dim=-1)
        # World-space thickness where T drops 0.9 -> 0.1
        ray_len = torch.linalg.norm(rd_t, dim=-1) * (tf_t - tn_t)
        f90 = (T <= 0.9).float()
        f10 = (T <= 0.1).float()
        has_both = (f90.sum(-1) > 0) & (f10.sum(-1) > 0)
        i90 = f90[has_both].argmax(-1).float() / N
        i10 = f10[has_both].argmax(-1).float() / N
        dw = (i10 - i90).clamp(min=0.0) * ray_len[has_both]
        dists.append(dw.numpy())
    dw_all = np.concatenate(dists)
    print(f"  {ckpt_path.stem:15s} H={a['H']:2d} beta={beta:4.2f} | T 0.9->0.1 thickness: med={np.median(dw_all):.4f} p25={np.percentile(dw_all,25):.4f} p75={np.percentile(dw_all,75):.4f} mean={dw_all.mean():.4f}")


def audit_rans(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["final_ema_state"] if "final_ema_state" in ck else ck["state"]
    L = int(ck["args"]["L"])
    qs = []
    tot_ent_b = 0.0
    print(f"\n  [{ckpt_path.stem}] per-layer hidden entropy (k=49):")
    for k in range(L):
        w = st[f"Ws.{k}.w"].cpu().numpy().astype(np.float32)
        s = float(st[f"Ws.{k}.scale"].item())
        q, _ = quant_sym(w, 49, s)
        qs.append(q.ravel())
        ent, eb = entropy_bytes(q, 49)
        tot_ent_b += eb
        edge_pct = 100.0 * float(((q == 0) | (q == 48)).mean())
        print(f"    W{k}: n={q.size:5d} H={ent:.4f} b/w (ideal {eb:7.1f} B) | std_u={((q/24-1)).std():.3f} | edge={edge_pct:.2f}%")
    flat = np.concatenate(qs)
    ent_all, eb_all = entropy_bytes(flat, 49)
    base_enc, base_tau, base_dist, _, _ = RC.encode_best_tau(flat, 49)
    print(f"    JOINT ideal={eb_all:.1f} B | SUM_LAYERS ideal={tot_ent_b:.1f} B (gap {eb_all-tot_ent_b:+.1f} B) | base rANS={len(base_enc)} B ({base_dist} tau={base_tau})")

    # Generalized Gaussian sweep (joint)
    best_gg = (10**9, None)
    for p_exp in (1.5, 1.75, 2.0, 2.25, 2.5, 3.0):
        for tau in (0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.44, 0.52):
            F, C = build_gen_cdf(49, tau, p_exp)
            enc = RC.rans95_encode(flat, F, C)
            if len(enc) < best_gg[0]:
                best_gg = (len(enc), (p_exp, tau))
    print(f"    GenGauss joint best: {best_gg[0]} B (p={best_gg[1][0]}, tau={best_gg[1][1]}) | delta vs base={best_gg[0]-len(base_enc):+d} B")

    # Continuous tail mass at edges (joint)
    best_tl = (10**9, None)
    for p_exp in (1.75, 2.0, 2.25):
        for tau in (0.20, 0.24, 0.28, 0.32, 0.36, 0.42):
            F, C = build_tail_cdf(49, tau, p_exp)
            enc = RC.rans95_encode(flat, F, C)
            if len(enc) < best_tl[0]:
                best_tl = (len(enc), (p_exp, tau))
    print(f"    TailEdge joint best: {best_tl[0]} B (p={best_tl[1][0]}, tau={best_tl[1][1]}) | delta vs base={best_tl[0]-len(base_enc):+d} B")

    # Per-layer tau (Gaussian p=2.0 and GenGauss)
    for name, p_list in (("Per-layer Gauss", (2.0,)), ("Per-layer GenGauss", (1.5, 1.75, 2.0, 2.25, 2.5))):
        tot_b = 0
        best_cfg = []
        for q_l in qs:
            bl = (10**9, None)
            for p_exp in p_list:
                for tau in (0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.42, 0.50, 0.62):
                    F, C = build_gen_cdf(49, tau, p_exp)
                    enc = RC.rans95_encode(q_l, F, C)
                    if len(enc) < bl[0]:
                        bl = (len(enc), (p_exp, tau))
            tot_b += bl[0]; best_cfg.append(bl[1])
        print(f"    {name:18s}: {tot_b} B {best_cfg} | delta vs base={tot_b-len(base_enc):+d} B")


@torch.no_grad()
def test_mixed_io(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["state"]
    a = ck["args"]
    data = T4.load_rays(use_all=False, val_count=6)
    H = int(a["H"])

    def eval_with_state(st_mod):
        m = T4.R4NeRF(arch=a["arch"], H=H, L=int(a["L"]), w0=float(a["w0"]),
                      act=a["act"], render_head=a["render_head"], k_hid=int(a["k_hid"]),
                      k_io=925, view_mode=a["view_mode"]).cpu()
        m.load_state_dict(st_mod); m.eval()
        return T4.eval_val(m, data, torch.device("cpu"), N=64, qmode="hard", ss2x2=False)

    def req(t, lv):
        arr = t.cpu().numpy().astype(np.float32)
        s = float(max(np.abs(arr).max(), 0.05) * 1.001)
        q = np.clip(np.round((np.clip(arr, -s, s) / s + 1.0) * ((lv - 1) * 0.5)), 0, lv - 1)
        return torch.from_numpy(((q / ((lv - 1) * 0.5) - 1.0) * s).astype(np.float32))

    # Baseline: all IO at 925
    st0 = {k: v.clone() for k, v in st.items()}
    for nm in ("A.w", "b0.w", "V.w", "Wout.w", "bout.w"):
        st0[nm] = req(st0[nm], 925)
    p0 = eval_with_state(st0)

    # Mixed 1: RGB cols (Wout[:,1:]) & V at 95 levels (1 B/w, saves 0.5 B/w on 6H weights!)
    st1 = {k: v.clone() for k, v in st0.items()}
    st1["V.w"] = req(st["V.w"], 95)
    wo = st1["Wout.w"].clone()
    wo[:, 1:] = req(st["Wout.w"][:, 1:], 95)
    st1["Wout.w"] = wo
    p1 = eval_with_state(st1)

    # Mixed 2: RGB cols & V at 49 levels (0.77 B/w)
    st2 = {k: v.clone() for k, v in st0.items()}
    st2["V.w"] = req(st["V.w"], 49)
    wo2 = st2["Wout.w"].clone()
    wo2[:, 1:] = req(st["Wout.w"][:, 1:], 49)
    st2["Wout.w"] = wo2
    p2 = eval_with_state(st2)

    # Mixed 3: ONLY RGB cols at 95 (keep V at 925)
    st3 = {k: v.clone() for k, v in st0.items()}
    wo3 = st3["Wout.w"].clone()
    wo3[:, 1:] = req(st["Wout.w"][:, 1:], 95)
    st3["Wout.w"] = wo3
    p3 = eval_with_state(st3)

    save1 = int(math.ceil(6 * H * 0.5))
    save2 = int(math.ceil(6 * H * 0.73))
    print(f"  Mixed IO on {ckpt_path.stem} (H={H}, val 94..99):")
    print(f"    all-925 baseline      : {p0:.4f} dB")
    print(f"    RGB+V -> 95  (-{save1:3d} B): {p1:.4f} dB (delta {p1-p0:+.4f})")
    print(f"    RGB+V -> 49  (-{save2:3d} B): {p2:.4f} dB (delta {p2-p0:+.4f})")
    print(f"    RGB only->95 (-{save1//2:3d} B): {p3:.4f} dB (delta {p3-p0:+.4f})")


def check_scale_prec():
    sys.path.insert(0, str(ROOT / "experiments" / "r4_arch"))
    import export_r4 as E4
    ck = torch.load(ROOT / "experiments/r4_arch/full/r4_studio.pt", map_location="cpu", weights_only=False)
    st = ck["final_ema_state"]
    a = ck["args"]
    for prec in (4, 6):
        orig_fmt = E4.fmt_f
        E4.fmt_f = lambda v, _p=prec, _orig=orig_fmt: _orig(v, prec)
        op = Path(f"/tmp/r5_p{prec}.py")
        tb, diff = E4.export_r4(ROOT / "experiments/r4_arch/full/r4_studio.pt", op, io_mode=925, codec="rans", use_final_ema=True)
        print(f"  scale prec={prec}: {tb} B | parity={diff:.4f} dB")
        E4.fmt_f = orig_fmt
        op.unlink()


def main():
    print("=== 1) Transmittance Thickness (T 0.9 -> 0.1, world units, train views 0..3) ===")
    data = T4.load_rays(use_all=False, val_count=6)
    transmittance_thickness(ROOT / "experiments/r4_arch/full/r4_subpng.pt", data)
    transmittance_thickness(ROOT / "experiments/r4_arch/full/r4_studio.pt", data)

    print("\n=== 2) rANS95 Probability Model Audit ===")
    audit_rans(ROOT / "experiments/r4_arch/full/r4_subpng.pt")
    audit_rans(ROOT / "experiments/r4_arch/full/r4_studio.pt")

    print("\n=== 3) Post-Hoc Mixed I/O Precision ===")
    test_mixed_io(ROOT / "experiments/r4_arch/probesB/p4_u46_neus.pt")

    print("\n=== 4) Scale Literal Precision (r4_studio.pt) ===")
    check_scale_prec()


if __name__ == "__main__":
    main()
