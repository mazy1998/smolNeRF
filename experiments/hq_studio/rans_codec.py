#!/usr/bin/env python3
"""Pure-Python/NumPy base-93 rANS codec (AST-clean, zero forbidden imports).

Encodes integer symbols 0..K-1 into printable ASCII bytes (no \\, no ", no newline).
Alphabet: 93 chars = chr(32..126) minus chr(34) ('"') and chr(92) ('\\').
"""
import time
import numpy as np

# Build exact 93-char safe alphabet (no quote, no backslash)
SAFE_CHARS = [c for c in range(32, 127) if c not in (34, 92)]
assert len(SAFE_CHARS) == 93
# Note: in decoded code, a tiny 1-line LUT maps ord -> 0..92, OR simpler:
# Use contiguous 35..126 (92 chars) and avoid ONLY backslash by shifting >=92 by +1!
# Wait: chr(35..91) is 57 chars, chr(93..126) is 34 chars -> 91 contiguous without quote/backslash!
# Even better: chr(35..126) has 92 chars; just avoid `\` at end and `\"` never appears because `"` is 34!
# YES! bytes 35..126 ('#'..'~') has ZERO '"' (34) and ZERO '\n' (10).
# Inside rb"""...""", backslash is LITERAL unless followed by '"' or at the VERY END of string!
# So ALL 92 chars 35..126 are 100% safe inside rb"""...""" as long as the last byte isn't 92 ('\\')!
# Even better: bytes 33..126 ('!'..'~') minus 34 ('"') = 93 chars! Only `b = (c - 33) - (c > 34)`.
# Wait: inside rb"""...""" single/double `"` are fine too, just avoid `"""` and ending `"` or `\`.
# To keep decoder code tiny AND 92-level clean: use 35..126 (92 chars), base=92, avoid trailing '\' (pad 1 char if needed)!
# Let's check 93 chars: 33..126 excluding 34 ('"') and remap 33->92? No, 1 extra subtraction:
#   b = frombuffer(rb"""...""", 'u1') - 33; b -= b > 1
# Wait: inside rb"""...""", `\"` never happens because 34 is excluded!
# So only trailing `\` could happen -> append a dummy '!' if last byte is 92!
# Cost: +5 bytes of code, +0.0156 bits/byte (saves ~45 bytes on 28KB!).

BASE = 93
BITS = 12
M = 1 << BITS  # 4096
L = 1 << 18    # 262144 (note: max s before renorm is L * 93 = 24,379,392 < 2^25)


def make_safe_bytes(digits):
    """Map array/list of digits in 0..92 -> bytes in 33..126 excluding 34 ('\"')."""
    arr = np.asarray(digits, dtype=np.uint8)
    assert arr.max() < 93
    # 0 -> 33, 1 -> 35, 2 -> 36, ..., 92 -> 126
    ch = arr + 33 + (arr > 0).astype(np.uint8)
    if ch[-1] == 92:  # avoid trailing backslash in rb"""..."""
        ch = np.append(ch, np.uint8(33))
    return bytes(ch)


def build_freq_table(syms, K, total=M):
    """Allocate integer frequencies summing to `total` with >=1 for every observed symbol."""
    counts = np.bincount(syms, minlength=K).astype(np.float64)
    present = counts > 0
    freqs = np.zeros(K, dtype=np.int64)
    if present.sum() == 0:
        freqs[0] = total
        return freqs
    # Allocate at least 1 to every present symbol, rest proportional to count
    base = present.astype(np.int64)
    rem = total - int(base.sum())
    scaled = counts / counts.sum() * rem
    add = np.floor(scaled).astype(np.int64)
    freqs = base + add
    leftover = total - int(freqs.sum())
    frac = scaled - add
    frac[~present] = -1.0
    order = np.argsort(-frac)
    for idx in order[:leftover]:
        freqs[idx] += 1
    assert freqs.sum() == total
    assert np.all(freqs[present] >= 1)
    return freqs


def rans_encode(syms, freqs):
    """Encode 1D uint/int array `syms` in 0..K-1 using `freqs` (sum=M) -> list of base-93 digits."""
    freqs = np.asarray(freqs, dtype=np.int64)
    assert freqs.sum() == M
    cum = np.zeros(len(freqs) + 1, dtype=np.int64)
    cum[1:] = np.cumsum(freqs)

    s = L
    out_rev = []
    # Encode in reverse order so decoder reads forward
    for sym in syms[::-1]:
        f = int(freqs[sym])
        c = int(cum[sym])
        # Renormalize while s >= ((L >> BITS) * f) * BASE  ->  s_max = f * ((L >> BITS) * BASE) - 1
        x_max = ((L >> BITS) * f) * BASE
        while s >= x_max:
            out_rev.append(s % BASE)
            s //= BASE
        s = ((s // f) << BITS) + (s % f) + c
    # Flush final state s as base-93 digits (big-endian on decode, push LSB first here)
    while s > 0:
        out_rev.append(s % BASE)
        s //= BASE
    digits = out_rev[::-1]
    return make_safe_bytes(digits), len(digits)


def rans_decode_py(data_bytes, freqs, n_syms):
    """Exact reference decoder matching the minimal AST-clean code placed in submissions."""
    d = np.frombuffer(data_bytes, dtype=np.uint8).astype(np.int64) - 33
    d -= (d > 1)
    # Wait: check exact inverse!
    # Encode: 0 -> 33 (d=0), 1 -> 35 (d=2), ..., 92 -> 126 (d=93)
    # So: d = ch - 33; d -= (d > 0)  <-- CHECK: 0 -> 0; 2 -> 1; 93 -> 92!
    d = np.frombuffer(data_bytes, dtype=np.uint8) - 33
    d = d - (d > 0)
    dl = d.tolist()

    # Read initial state (first digits until s >= L)
    s = 0
    j = 0
    while s < L:
        s = s * 93 + dl[j]
        j += 1

    F = freqs.tolist()
    C = [0]
    for f in F:
        C.append(C[-1] + f)
    T = np.repeat(np.arange(len(F)), freqs).tolist()

    out = [0] * n_syms
    for i in range(n_syms):
        r = s & 4095
        k = T[r]
        out[i] = k
        s = F[k] * (s >> 12) + r - C[k]
        while s < L:
            s = s * 93 + dl[j]
            j += 1
    return np.array(out, dtype=np.int64)


def self_test():
    rng = np.random.default_rng(0)
    # Realistic Laplacian quantized weights (60k params, 31 levels, entropy ~3.0 bits)
    N = 60000
    K = 31
    w = rng.laplace(0.0, 1.5, size=N)
    syms = np.clip(np.round(w) + K // 2, 0, K - 1).astype(np.int64)
    freqs = build_freq_table(syms, K)
    p = freqs[freqs > 0] / M
    H = -np.sum(p * np.log2(p))
    ideal_bytes = N * H / np.log2(93)

    t0 = time.perf_counter()
    blob, ndig = rans_encode(syms, freqs)
    t_enc = (time.perf_counter() - t0) * 1000

    # Check printable ASCII safety
    assert all(32 <= b <= 126 and b != 34 for b in blob)
    assert blob[-1] != 92

    t0 = time.perf_counter()
    rec = rans_decode_py(blob, freqs, N)
    t_dec = (time.perf_counter() - t0) * 1000

    assert np.array_equal(syms, rec), "MISMATCH!"
    print(f"PASS! N={N}, K={K}, H={H:.3f} b/sym | ideal={ideal_bytes:.0f} B | actual={len(blob)} B "
          f"(overhead={len(blob)-ideal_bytes:.1f} B) | enc={t_enc:.1f} ms | dec={t_dec:.1f} ms")


if __name__ == "__main__":
    self_test()
