#!/usr/bin/env python3
"""Round 8 Entropy Codec: Spike-and-Slab / Generalized-Gaussian + Base-95/96 rANS.

Supports:
  1. Base-95 printable ASCII (32..126 -> 0..94, decoded with `a=r_[*...]-32`)
  2. Base-96 ASCII (32..126 -> 0..94, '\\n' (10) -> 95, decoded with `a=(r_[*...]-32)%117`)
     Wait: check exact arithmetic for byte 10: (10 - 32) % 117 = (-22) % 117 = 95!
     And for bytes 32..126: (b - 32) % 117 = 0..94 (unchanged)!
     Legal per eval.py: ALLOWED_ASCII = {10} | set(range(32, 127)).
  3. Tie-free parametric PMFs (F = int_(4e3 * w) + 1, zero argsort, zero abs()):
     - gauss         : exp(-.5*(u/tau)**2)
     - gengaus_0.5   : exp(-((u/tau)**2)**.5)    (Laplace, zero abs()!)
     - gengaus_0.35  : exp(-((u/tau)**2)**.35)   (Sub-Laplace |u/tau|^0.7, zero abs()!)
     - Optional zero spike: F[mid] += boost      (+12 B decoder cost)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SCALE_K = 4000.0


def fmt_f(v: float, prec: int = 4) -> str:
    s = f"{v:.{prec}g}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def fmt_boost(b: int) -> str:
    b = int(b)
    if b <= 0:
        return "0"
    if b % 1000 == 0 and b >= 1000:
        return f"{b // 1000}000" if len(f"{b // 1000}e3") >= len(str(b)) else f"{b // 1000}e3"
    if b % 100 == 0 and b >= 100:
        s_e = f"{b // 100}e2"
        return s_e if len(s_e) < len(str(b)) else str(b)
    return str(b)


def shannon_entropy(symbols: np.ndarray, levels: int) -> float:
    cnt = np.bincount(symbols.reshape(-1), minlength=levels).astype(np.float64)
    p = cnt / max(cnt.sum(), 1.0)
    nz = p[p > 0]
    return float(-np.sum(nz * np.log2(nz)))


def build_cdf_r8(
    levels: int,
    tau: float,
    dist: str = "gauss",
    boost: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    u = np.linspace(-1.0, 1.0, levels, dtype=np.float64)
    tau = max(float(tau), 1e-4)
    if dist == "gauss":
        w = np.exp(-0.5 * (u / tau) ** 2)
    elif dist.startswith("notch_"):
        gap = max(float(dist.split("_", 1)[1]), 1e-4)
        w = np.exp(-0.5 * (u / tau) ** 2) * (1.0 - np.exp(-(u / gap) ** 2))
    elif dist.startswith("gengaus_"):
        p_exp = float(dist.split("_", 1)[1])
        w = np.exp(-((u / tau) ** 2) ** p_exp)
    else:
        raise ValueError(f"Unknown dist: {dist}")
    F = np.floor(SCALE_K * w).astype(np.int64) + 1
    if boost > 0:
        F[levels // 2] += int(boost)
    M = int(F.sum())
    C = np.zeros(levels, dtype=np.int64)
    C[1:] = np.cumsum(F[:-1])
    return F, C, M


def pmf_expr_r8(levels: int, tau: float, dist: str = "gauss", boost: int = 0) -> str:
    u_expr = f"linspace(-1,1,{levels})"
    ts = fmt_f(tau, 4)
    if dist == "gauss":
        expr = f"F=int_(4e3*exp(-.5*({u_expr}/{ts})**2))+1"
    elif dist.startswith("notch_"):
        gap = max(float(dist.split("_", 1)[1]), 1e-4)
        gs = fmt_f(gap, 4)
        expr = f"u={u_expr};F=int_(4e3*exp(-.5*(u/{ts})**2)*(1-exp(-(u/{gs})**2)))+1"
    elif dist.startswith("gengaus_"):
        p_exp = float(dist.split("_", 1)[1])
        ps = fmt_f(p_exp, 4)
        expr = f"F=int_(4e3*exp(-(({u_expr}/{ts})**2)**{ps}))+1"
    else:
        raise ValueError(f"Unknown dist: {dist}")
    if boost > 0:
        bs = str(int(boost))
        expr += f";F[{levels // 2}]+={bs}"
    return expr


def rans_encode(symbols: np.ndarray, F: np.ndarray, C: np.ndarray, M: int, base: int = 96) -> bytes:
    syms = [int(s) for s in symbols.reshape(-1)]
    F_l = [int(x) for x in F]
    C_l = [int(x) for x in C]
    x = int(M)
    digits: list[int] = []
    for s in reversed(syms):
        f_s = F_l[s]
        c_s = C_l[s]
        x_max = base * f_s
        while x >= x_max:
            digits.append(x % base)
            x //= base
        x = (x // f_s) * M + (x % f_s) + c_s
    while x > 0:
        digits.append(x % base)
        x //= base
    digits.reverse()
    if base == 95:
        return bytes(d + 32 for d in digits)
    if base == 96:
        return bytes(10 if d == 95 else d + 32 for d in digits)
    raise ValueError(f"Unsupported base: {base}")


def rans_decode(raw_bytes: bytes, n_syms: int, F: np.ndarray, C: np.ndarray, M: int, base: int = 96) -> np.ndarray:
    if base == 95:
        bs = [b - 32 for b in raw_bytes]
    elif base == 96:
        bs = [(b - 32) % 117 for b in raw_bytes]
    else:
        raise ValueError(f"Unsupported base: {base}")
    p = 0
    x = 0
    nb = len(bs)
    out = np.empty(n_syms, dtype=np.int64)
    for i in range(n_syms):
        while x < M and p < nb:
            x = x * base + bs[p]
            p += 1
        r = x % M
        j = int(np.searchsorted(C, r, side="right")) - 1
        out[i] = j
        x = (x // M) * int(F[j]) + r - int(C[j])
    return out


def _estimate_rate_bytes(symbols: np.ndarray, F: np.ndarray, M: int, base: int) -> float:
    cnt = np.bincount(symbols.reshape(-1), minlength=len(F)).astype(np.float64)
    nll_bits = -float(np.sum(cnt * np.log2(np.maximum(F.astype(np.float64), 1.0) / float(M))))
    return nll_bits / math.log2(float(base))


def encode_best_r8(
    symbols: np.ndarray,
    levels: int,
    base: int = 96,
    allow_spike: bool = True,
    dists: tuple[str, ...] = ("gauss", "gengaus_0.5", "gengaus_0.35"),
) -> dict[str, Any]:
    """Find (dist, tau, boost) minimizing (encoded_bytes + pmf_expr_len + base_overhead).

    Uses fast KL/NLL cross-entropy estimate to rank candidates, then runs exact
    rANS encoding + round-trip verification on the top candidates.
    """
    syms = np.asarray(symbols, dtype=np.int64).reshape(-1)
    mid = levels // 2
    p0 = float(np.mean(syms == mid))
    taus = (0.14, 0.18, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.35, 0.40, 0.45, 0.52)
    base_overhead = 6 if base == 96 else 0  # `(... )%117`

    candidates: list[tuple[float, str, float, int, str]] = []
    search_dists = list(dists)
    if allow_spike and p0 >= 0.12:
        search_dists.extend(["notch_0.08", "notch_0.11", "notch_0.14", "notch_0.17", "notch_0.20"])
    for dist in search_dists:
        for tau in taus:
            F0, _, M0 = build_cdf_r8(levels, tau, dist=dist, boost=0)
            expr0 = pmf_expr_r8(levels, tau, dist=dist, boost=0)
            est0 = _estimate_rate_bytes(syms, F0, M0, base) + len(expr0) + base_overhead
            candidates.append((est0, dist, tau, 0, expr0))

            if allow_spike:
                rest = float(M0 - int(F0[mid]))
                raw_est = p0 / max(1.0 - p0, 1e-3) * rest - float(F0[mid])
                if raw_est > 100.0:
                    seen_b: set[int] = set()
                    for mult in (0.7, 1.0, 1.3):
                        b_val = int(round(raw_est * mult, -2))
                        if b_val <= 0 or b_val in seen_b:
                            continue
                        seen_b.add(b_val)
                        Fb, _, Mb = build_cdf_r8(levels, tau, dist=dist, boost=b_val)
                        exprb = pmf_expr_r8(levels, tau, dist=dist, boost=b_val)
                        estb = _estimate_rate_bytes(syms, Fb, Mb, base) + len(exprb) + base_overhead
                        candidates.append((estb, dist, tau, b_val, exprb))

    candidates.sort(key=lambda t: t[0])
    best: dict[str, Any] | None = None
    for _, dist, tau, boost, expr in candidates[:12]:
        F, C, M = build_cdf_r8(levels, tau, dist=dist, boost=boost)
        enc = rans_encode(syms, F, C, M, base=base)
        dec = rans_decode(enc, len(syms), F, C, M, base=base)
        assert np.array_equal(syms, dec), f"rANS round-trip mismatch! base={base} dist={dist} tau={tau} boost={boost}"
        score = len(enc) + len(expr) + base_overhead
        if best is None or score < best["score"]:
            best = {
                "enc": enc,
                "base": base,
                "dist": dist,
                "tau": tau,
                "boost": boost,
                "pmf_expr": expr,
                "F": F,
                "C": C,
                "M": M,
                "score": score,
                "enc_bytes": len(enc),
                "pmf_len": len(expr),
                "base_overhead": base_overhead,
                "H_bits": shannon_entropy(syms, levels),
                "zero_pct": 100.0 * p0,
            }
    assert best is not None
    return best


def encode_best_any_base(
    symbols: np.ndarray,
    levels: int,
    allow_spike: bool = True,
    allow_base96: bool = True,
) -> dict[str, Any]:
    r95 = encode_best_r8(symbols, levels, base=95, allow_spike=allow_spike)
    if not allow_base96:
        return r95
    r96 = encode_best_r8(symbols, levels, base=96, allow_spike=allow_spike)
    return r96 if r96["score"] < r95["score"] else r95


def sanitize_literal(raw: bytes) -> str:
    """Emit a safe Python raw bytes literal containing ASCII 32..126 and optional '\\n' (10)."""
    assert all(b == 10 or 32 <= b <= 126 for b in raw), "Non-allowed byte in payload!"
    if len(raw) == 0:
        return 'rb""'
    if b'"""' not in raw and raw[-1] not in (ord('"'), ord("\\")):
        # Note: Python raw triple-quoted bytes literal preserves literal '\n' as byte 10,
        # provided file is written with newline='\n' (no CRLF translation).
        return 'rb"""' + raw.decode("ascii") + '"""'
    if b"'''" not in raw and raw[-1] not in (ord("'"), ord("\\")):
        return "rb'''" + raw.decode("ascii") + "'''"
    if len(raw) <= 3:
        # Handle tiny edge chunks containing quotes/backslashes using standard bytes literal
        parts = []
        for b in raw:
            if b == 10:
                parts.append(r"\n")
            elif b == ord("\\"):
                parts.append(r"\\")
            elif b == ord('"'):
                parts.append(r'\"')
            else:
                parts.append(chr(b))
        return 'b"' + "".join(parts) + '"'
    mid = len(raw) // 2
    while mid > 1 and raw[mid - 1] in (ord('"'), ord("\\"), ord("'")):
        mid -= 1
    if mid <= 1:
        mid = len(raw) // 2
        while mid < len(raw) - 1 and raw[mid - 1] in (ord('"'), ord("\\"), ord("'")):
            mid += 1
        if mid >= len(raw) - 1:
            mid = len(raw) // 2
    return sanitize_literal(raw[:mid]) + "+" + sanitize_literal(raw[mid:])


def verify_literal_roundtrip(raw: bytes, base: int = 96) -> None:
    lit = sanitize_literal(raw)
    if base == 96:
        code = f"from numpy import *\na=(r_[*{lit}]-32)%117\n"
    else:
        code = f"from numpy import *\na=r_[*{lit}]-32\n"
    ns: dict[str, Any] = {}
    exec(compile(code, "<lit_test>", "exec"), ns)
    got = ns["a"]
    exp = np.array([(b - 32) % 117 if base == 96 else (b - 32) for b in raw], dtype=got.dtype)
    assert np.array_equal(got, exp), "Literal round-trip mismatch!"


def _self_test():
    sys.path.insert(0, str(ROOT))
    import eval as E  # noqa: E402
    import tempfile

    rng = np.random.default_rng(0)
    # 1. Gaussian synthetic (like R6 Studio)
    x = rng.normal(0.0, 0.30, size=28900)
    s_gauss = np.clip(np.round((np.clip(x, -1, 1) + 1) * 24), 0, 48).astype(np.int64)
    # 2. 35% zero spike-and-slab synthetic
    z_mask = rng.random(28900) < 0.35
    s_spike = s_gauss.copy()
    s_spike[z_mask] = 24

    for name, syms in [("gauss", s_gauss), ("spike35", s_spike)]:
        r95 = encode_best_r8(syms, 49, base=95)
        r96 = encode_best_r8(syms, 49, base=96)
        verify_literal_roundtrip(r95["enc"], base=95)
        verify_literal_roundtrip(r96["enc"], base=96)
        print(
            f"[{name:7s}] H={r95['H_bits']:.3f} b/w zeros={r95['zero_pct']:.1f}% | "
            f"b95: {r95['enc_bytes']}B ({r95['dist']} tau={r95['tau']} boost={r95['boost']}, score={r95['score']}) | "
            f"b96: {r96['enc_bytes']}B ({r96['dist']} tau={r96['tau']} boost={r96['boost']}, score={r96['score']})"
        )
        assert b"\n" in r96["enc"], "Expected newline byte 10 to appear in base-96 stream"

        # Audit a dummy .py file containing literal '\n' inside rb"""..."""
        lit = sanitize_literal(r96["enc"])
        dummy = (
            f"from numpy import *\n"
            f"a=(r_[*{lit}]-32)%117\n"
            f"{r96['pmf_expr']};C=r_[0,cumsum(F[:-1])];M=int(F.sum())\n"
            f"def r(p,f):return zeros((100,100,3))\n"
        )
        assert "abs(" not in dummy
        with tempfile.NamedTemporaryFile("wb", suffix=".py", delete=False) as tf:
            tf.write(dummy.encode("ascii"))
            tpath = Path(tf.name)
        try:
            raw_a, src_a = E.audit_source(tpath)
            ns: dict[str, Any] = {}
            exec(compile(src_a, str(tpath), "exec"), ns)
            assert ns["M"] == r96["M"]
            assert len(ns["a"]) == len(r96["enc"])
            print(f"  audit_source OK ({len(raw_a)} B, literal newlines={r96['enc'].count(10)})")
        finally:
            tpath.unlink(missing_ok=True)
    print("codec_r8 self-test PASSED!")


if __name__ == "__main__":
    _self_test()
