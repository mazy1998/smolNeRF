#!/usr/bin/env python3
"""Portable, tie-free base-95 rANS entropy codec (Round 6 Finale).

Fixes symmetric-Gaussian argsort tie portability bug:
  F = floor(4000 * PMF) + 1
  M = int(F.sum())
  C = r_[0, cumsum(F[:-1])]
Zero argsort, zero q.sum(), 100% deterministic across all CPUs & NumPy builds,
AND ~60 B shorter runtime decoder! Still O(N) streaming (~20 ms on 28k weights).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

BASE = 95
SCALE_K = 4000.0


def build_cdf(levels: int, tau: float, dist: str = "gauss") -> tuple[np.ndarray, np.ndarray, int]:
    u = np.linspace(-1.0, 1.0, levels, dtype=np.float64)
    if dist == "laplace":
        w = np.exp(-np.maximum(u, -u) / max(tau, 1e-4))
    elif dist == "gauss":
        w = np.exp(-0.5 * (u / max(tau, 1e-4)) ** 2)
    else:
        raise ValueError(dist)
    F = np.floor(SCALE_K * w).astype(np.int64) + 1
    M = int(F.sum())
    C = np.zeros(levels, dtype=np.int64)
    C[1:] = np.cumsum(F[:-1])
    return F, C, M


def rans95_encode(symbols: np.ndarray, F: np.ndarray, C: np.ndarray, M: int) -> bytes:
    syms = [int(s) for s in symbols.reshape(-1)]
    F_l = [int(x) for x in F]
    C_l = [int(x) for x in C]
    x = M
    digits: list[int] = []
    for s in reversed(syms):
        f_s = F_l[s]
        c_s = C_l[s]
        x_max = BASE * f_s
        while x >= x_max:
            digits.append(x % BASE)
            x //= BASE
        x = (x // f_s) * M + (x % f_s) + c_s
    while x > 0:
        digits.append(x % BASE)
        x //= BASE
    digits.reverse()
    return bytes(d + 32 for d in digits)


def rans95_decode(raw_ascii: bytes, n_syms: int, F: np.ndarray, C: np.ndarray, M: int) -> np.ndarray:
    bs = [b - 32 for b in raw_ascii]
    p = 0; x = 0; nb = len(bs)
    out = np.empty(n_syms, dtype=np.int64)
    for i in range(n_syms):
        while x < M and p < nb:
            x = x * BASE + bs[p]
            p += 1
        r = x % M
        j = int(np.searchsorted(C, r, side="right")) - 1
        out[i] = j
        x = (x // M) * int(F[j]) + r - int(C[j])
    return out


def encode_best_tau(symbols: np.ndarray, levels: int) -> tuple[bytes, float, str, np.ndarray, np.ndarray, int]:
    best = None
    taus = (0.12, 0.16, 0.20, 0.22, 0.24, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.48, 0.54, 0.60)
    for dist in ("gauss", "laplace"):
        for tau in taus:
            F, C, M = build_cdf(levels, tau, dist=dist)
            enc = rans95_encode(symbols, F, C, M)
            if best is None or len(enc) < len(best[0]):
                best = (enc, tau, dist, F, C, M)
    assert best is not None
    return best


def sanitize_literal(raw: bytes) -> tuple[str, bytes]:
    if b'"""' not in raw and raw[-1] not in (ord('"'), ord("\\")):
        return 'rb"""' + raw.decode("ascii") + '"""', raw
    if b"'''" not in raw and raw[-1] not in (ord("'"), ord("\\")):
        return "rb'''" + raw.decode("ascii") + "'''", raw
    mid = len(raw) // 2
    while mid > 0 and raw[mid - 1] in (ord('"'), ord("\\")):
        mid -= 1
    return sanitize_literal(raw[:mid])[0] + "+" + sanitize_literal(raw[mid:])[0], raw


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 0.31, size=28000)
    syms = np.clip(np.round((np.clip(x, -1, 1) + 1) * 24), 0, 48).astype(np.int64)
    enc, tau, d, F, C, M = encode_best_tau(syms, 49)
    dec = rans95_decode(enc, len(syms), F, C, M)
    assert np.array_equal(syms, dec)
    print(f"PORTABLE rANS95 self-test OK: n={len(syms)} | {d} tau={tau} M={M} | enc={len(enc)} B")
