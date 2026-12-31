#!/usr/bin/env python3
"""Printable-ASCII packing & entropy coding utilities for smolNeRF submissions."""
import numpy as np


def encode_rb92(vals):
    """Encode array of integers in [0, 91] into safe rb"..." literal bytes (35..126).
    Guarantees NO double-quote (34) and avoids trailing backslash (92).
    """
    vals = np.asarray(vals, dtype=np.int64).reshape(-1)
    assert vals.min() >= 0 and vals.max() <= 91, f"out of range: {vals.min()}..{vals.max()}"
    bs = (vals + 35).astype(np.uint8)
    s = bs.tobytes().decode("ascii")
    if s.endswith("\\"):
        # Nudge last byte down by 1 (safe in [35..125])
        bs[-1] = 91
        s = bs.tobytes().decode("ascii")
    assert '"' not in s and not s.endswith("\\")
    assert all(32 <= ord(c) < 127 for c in s)
    return s


def encode_rb95(vals):
    """Encode array of integers in [0, 94] into safe rb\"\"\"...\"\"\" literal bytes (32..126).
    Checks for triple double-quote and trailing backslash.
    """
    vals = np.asarray(vals, dtype=np.int64).reshape(-1)
    assert vals.min() >= 0 and vals.max() <= 94, f"out of range: {vals.min()}..{vals.max()}"
    bs = (vals + 32).astype(np.uint8)
    s = bs.tobytes().decode("ascii")
    # Verify no triple quotes and no trailing backslash
    if '"""' in s:
        raise ValueError('Payload contains """ — use rb92 or escape/nudge')
    if s.endswith("\\"):
        raise ValueError("Payload ends with backslash — nudge or pad")
    if s.endswith('"'):
        raise ValueError('Payload ends with quote — would merge with closing """')
    assert all(32 <= ord(c) < 127 for c in s)
    return s


def encode_bigint(n, base=92, start=35, min_len=0):
    """Encode non-negative Python int into base-92 (or base-95) ASCII string."""
    digits = []
    while n > 0:
        n, r = divmod(n, base)
        digits.append(r)
    while len(digits) < min_len:
        digits.append(0)
    digits.reverse()  # most significant first!
    if base == 92:
        # Handle trailing backslash carefully: if MSB-first ends in 92-35=57 ('\\'), pad with a leading 0
        # Wait: leading 0 doesn't change value of n! Trailing 0 changes value!
        if digits and digits[-1] + start == 92:
            raise ValueError("BigInt ends with backslash — adjust one param or add dummy LSB")
    s = "".join(chr(d + start) for d in digits)
    return s


def decode_bigint_check(s, base=92, start=35):
    n = 0
    for c in s.encode("ascii"):
        n = n * base + c - start
    return n


def pack_mixed_radix(groups):
    """Pack a list of (int_array, num_levels) into a single Python integer.
    Decode in exact REVERSE order of packing (or LIFO), so pass groups in decode order!
    We pack the FIRST group into the LOWEST digits so decoding extracts groups[0] first!
    """
    n = 0
    # Encode in reverse order so groups[0] is at the LSB
    for arr, q in reversed(groups):
        arr = np.asarray(arr, dtype=np.int64).reshape(-1)
        assert arr.min() >= 0 and arr.max() < q, f"val out of [0,{q}): {arr.min()}..{arr.max()}"
        for v in reversed(arr.tolist()):
            n = n * q + v
    return n


def pack_rans_check(syms, freqs):
    """Exact integer range coder / rANS encoder & decoder check for testing entropy gain.
    syms: list of ints in [0, K-1]
    freqs: list of positive ints summing to M (power of 2, e.g. 256 or 1024)
    """
    M = sum(freqs)
    cum = [0]
    for f in freqs:
        cum.append(cum[-1] + f)
    # rANS state
    L = 1 << 20
    x = L
    out = []
    B = 92  # base-92 digit output directly!
    for s in reversed(syms):
        fs = freqs[s]
        cs = cum[s]
        # renormalize
        xmax = ((L // M) * B) * fs
        while x >= xmax:
            out.append(x % B)
            x //= B
        x = (x // fs) * M + cs + (x % fs)
    # encode final x
    while x > 0:
        out.append(x % B)
        x //= B
    out.reverse()
    return out, cum, M


def unpack_rans_check(digits, n_syms, freqs, cum, M, B=92):
    # Reconstruct x from MSB digits (read enough initial digits)
    x = 0
    idx = 0
    L = 1 << 20
    while x < L and idx < len(digits):
        x = x * B + digits[idx]
        idx += 1
    out = []
    for _ in range(n_syms):
        slot = x % M
        # linear search for symbol
        s = 0
        while cum[s + 1] <= slot:
            s += 1
        out.append(s)
        x = freqs[s] * (x // M) + (slot - cum[s])
        while x < L and idx < len(digits):
            x = x * B + digits[idx]
            idx += 1
    return out


def compute_entropy_bytes(vals, levels, base=92):
    """Theoretical Shannon entropy bytes of discrete integer array."""
    vals = np.asarray(vals, dtype=np.int64).reshape(-1)
    _, counts = np.unique(vals, return_counts=True)
    p = counts / counts.sum()
    H_bits = -(p * np.log2(p)).sum()
    total_bits = H_bits * len(vals)
    return total_bits / np.log2(base), H_bits


def fmt_float(x, max_digits=3):
    """Shortest printable Python float literal representing x within reasonable tolerance."""
    s = f"{x:.{max_digits}f}"
    # strip trailing zeros
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    if s == "" or s == "-0":
        s = "0"
    return s


if __name__ == "__main__":
    # Quick self-test
    g = np.random.RandomState(0)
    vals = np.clip(np.round(g.randn(500) * 2.5 + 7), 0, 14).astype(np.int64)
    eb, h = compute_entropy_bytes(vals, 15)
    print(f"500 Gaussian q15 params: uniform={500*np.log2(15)/np.log2(92):.1f} B, entropy={eb:.1f} B ({h:.2f} b/p)")
    freqs = np.bincount(vals, minlength=15) + 1
    # scale to sum to 256
    f_s = np.maximum(1, np.round(freqs / freqs.sum() * 256).astype(int))
    digits, cum, M = pack_rans_check(vals.tolist(), f_s.tolist())
    dec = unpack_rans_check(digits, len(vals), f_s.tolist(), cum, M)
    assert dec == vals.tolist(), "rANS roundtrip failed!"
    print(f"rANS roundtrip OK! actual={len(digits)} B (base-92) vs entropy={eb:.1f} B")
