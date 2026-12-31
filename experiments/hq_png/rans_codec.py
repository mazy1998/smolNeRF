"""Exact radix-95 rANS entropy codec for smolNeRF printable-ASCII submissions.
Zero external dependencies at decode time (pure Python + NumPy).
"""
import ast
import math
import numpy as np

# Safe 95-symbol alphabet: bytes 32..126 excluding '"' (34), with '\n' (10) replacing '"'.
# Zero risk of '"""' terminating rb"""..."""! Only must avoid trailing '\\' (92).
# Even simpler: 94-symbol alphabet = bytes 32..126 excluding '"' (34) and '\\' (92), plus '\n' (10)?
# Wait: for 95-symbol, replacing '"' with '\n' (byte 10) keeps B=95 AND never has '"""'!
# And if last byte is '\\' (92), we just append one 0 digit (1 byte, 1/95 chance) or shift x_init!


def make_b95_bytes(digits: np.ndarray) -> bytes:
    """Map integers 0..94 to printable ASCII bytes, avoiding '\"' (34) via '\n' (10)."""
    assert digits.min() >= 0 and digits.max() < 95
    arr = digits.astype(np.uint8) + 32
    arr = np.where(arr == 34, np.uint8(10), arr)
    raw = arr.tobytes()
    assert b'"""' not in raw
    if raw.endswith(b"\\"):
        # Avoid trailing backslash escaping closing quotes
        raise ValueError("Ends with backslash; increment seed or append dummy digit")
    return raw


def make_b95_bytes_safe(digits: np.ndarray) -> bytes:
    """Same as make_b95_bytes but guarantees no trailing backslash (at most +1 byte)."""
    arr = digits.astype(np.uint8) + 32
    arr = np.where(arr == 34, np.uint8(10), arr)
    if arr[-1] == 92:
        arr = np.append(arr, np.uint8(32))
    raw = arr.tobytes()
    assert b'"""' not in raw and not raw.endswith(b"\\")
    return raw


def encode_freqs_to_probs(syms: np.ndarray, K: int, M: int = 4096) -> np.ndarray:
    """Compute exact normalized integer frequencies summing to M for symbols 0..K-1.
    Guarantees freqs[s] >= 1 for every symbol that appears in syms (or all symbols).
    """
    counts = np.bincount(syms, minlength=K).astype(np.float64)
    # Give 0 to unused symbols? Wait: keep >=1 for used, 0 OK for unused!
    used = counts > 0
    freqs = np.zeros(K, dtype=np.int64)
    # Proportional allocation ensuring >=1 for used
    n_used = int(used.sum())
    assert n_used <= M
    raw = counts[used] / counts[used].sum() * M
    fi = np.maximum(1, np.floor(raw).astype(np.int64))
    rem = M - int(fi.sum())
    if rem > 0:
        frac = raw - np.floor(raw)
        order = np.argsort(-frac)
        for j in range(rem):
            fi[order[j % len(order)]] += 1
    elif rem < 0:
        # Take from largest counts
        for _ in range(-rem):
            idx = np.argmax(fi)
            fi[idx] -= 1
    freqs[used] = fi
    assert freqs.sum() == M
    return freqs


def pack_freqs_sym(freqs: np.ndarray, M: int = 4096) -> tuple[bytes, np.ndarray]:
    """Pack symmetric frequencies around center K0 = len(freqs)//2 into base-94 ASCII bytes
    using a sqrt-like (or 2-byte/log) table, returning (ascii_bytes, exact_reconstructed_freqs).
    Wait: for exact minimal header, use non-zero radius H and store H+1 entries in 0..93 -> x^2/s!
    """
    K = len(freqs)
    center = K // 2
    # Symmetrize counts around center
    sym_max = max(int(freqs[center]), 1)
    # Find largest offset with nonzero frequency
    nz = np.where(freqs > 0)[0]
    rad = int(max(abs(nz.min() - center), abs(nz.max() - center)))
    sym = np.zeros(rad + 1, dtype=np.float64)
    sym[0] = freqs[center]
    for k in range(1, rad + 1):
        a = freqs[center - k] if center - k >= 0 else 0
        b = freqs[center + k] if center + k < K else 0
        sym[k] = 0.5 * (a + b)
    # Quantize with power law g^3 / 93^3 so small tails AND big zero spike both fit in 1 byte!
    mx = sym.max()
    q = np.clip(np.round((sym / mx) ** (1.0 / 3.0) * 94.0), 0, 94).astype(np.uint8)
    # Ensure any nonzero sym has at least q=1
    q[(sym > 0) & (q == 0)] = 1
    # Reconstruct exact freqs from q (same formula decoder uses!)
    raw_f = np.zeros(2 * rad + 1, dtype=np.float64)
    for k in range(rad + 1):
        val = float(q[k]) ** 3
        if k == 0:
            raw_f[rad] = val
        else:
            raw_f[rad - k] = val
            raw_f[rad + k] = val
    # Normalize to sum to M
    fi = np.floor(raw_f / raw_f.sum() * M).astype(np.int64)
    fi[(raw_f > 0) & (fi == 0)] = 1
    diff = M - int(fi.sum())
    fi[rad] += diff
    assert fi.sum() == M and (fi >= 0).all()
    f_bytes = make_b95_bytes_safe(q)
    return f_bytes, fi, rad


def rans_encode_b95(syms: np.ndarray, freqs: np.ndarray, M: int = 4096) -> np.ndarray:
    """Exact radix-95 rANS encoder. Symbols must be in 0..len(freqs)-1 with freqs[s]>0."""
    B = 95
    L = (B ** 3 // M) * M
    cum = np.zeros(len(freqs) + 1, dtype=np.int64)
    cum[1:] = np.cumsum(freqs)
    assert cum[-1] == M
    x = L
    out = []
    for s in reversed(syms.tolist()):
        f = int(freqs[s])
        assert f > 0, f"Zero freq for symbol {s}"
        c = int(cum[s])
        xm = (L // M) * B * f
        while x >= xm:
            out.append(x % B)
            x //= B
        x = (x // f) * M + (x % f) + c
    # Flush exact 4 digits (since x in [L, B*L-1] < B**4)
    for _ in range(4):
        out.append(x % B)
        x //= B
    return np.array(out[::-1], dtype=np.uint8)


def rans_decode_b95(digits: np.ndarray, n: int, freqs: np.ndarray, M: int = 4096) -> np.ndarray:
    B = 95
    L = (B ** 3 // M) * M
    cum = [0]
    for f in freqs:
        cum.append(cum[-1] + int(f))
    lut = [0] * M
    for k, f in enumerate(freqs):
        for j in range(cum[k], cum[k + 1]):
            lut[j] = k
    p = 0
    x = 0
    for _ in range(4):
        x = x * B + int(digits[p]); p += 1
    out = np.empty(n, dtype=np.int32)
    for i in range(n):
        q, r = divmod(x, M)
        s = lut[r]
        out[i] = s
        x = q * int(freqs[s]) + r - cum[s]
        while x < L and p < len(digits):
            x = x * B + int(digits[p]); p += 1
    return out


def pack_rans_centered_int(q_signed: np.ndarray, M: int = 4096) -> tuple[bytes, bytes, int, np.ndarray]:
    """Encode signed integers q_signed using symmetric empirical rANS table.
    Returns (freq_ascii, stream_ascii, rad, reconstructed_freqs).
    """
    rad_raw = int(np.max(np.abs(q_signed)))
    K = 2 * rad_raw + 1
    freqs_emp = encode_freqs_to_probs(q_signed + rad_raw, K, M=M)
    f_bytes, fi, rad = pack_freqs_sym(freqs_emp, M=M)
    assert rad == rad_raw
    digits = rans_encode_b95(q_signed + rad, fi, M=M)
    s_bytes = make_b95_bytes_safe(digits)
    # Self-verify exact round trip using the exact decoder logic
    dec_f = np.frombuffer(f_bytes, dtype=np.uint8)
    dec_f = np.where(dec_f < 32, 34, dec_f) - 32
    dec_f = dec_f[:rad + 1].astype(np.float64) ** 3
    rf = np.r_[dec_f[:0:-1], dec_f]
    fi2 = np.floor(rf / rf.sum() * M).astype(np.int64)
    fi2[(rf > 0) & (fi2 == 0)] = 1
    fi2[rad] += M - int(fi2.sum())
    assert np.array_equal(fi, fi2)
    dec_d = np.frombuffer(s_bytes, dtype=np.uint8)
    dec_d = np.where(dec_d < 32, 34, dec_d) - 32
    rec = rans_decode_b95(dec_d, len(q_signed), fi2, M=M) - rad
    assert np.array_equal(q_signed, rec), "rANS round-trip mismatch!"
    return f_bytes, s_bytes, rad, fi2


def pack_rans_raw_table(q_signed: np.ndarray, M: int = 4096) -> tuple[bytes, bytes, int, int, np.ndarray]:
    """Encode arbitrary (possibly asymmetric!) signed integers using exact power-law quantized freq table.
    Supports huge zero spikes and exact tail coverage!
    Returns (freq_ascii, stream_ascii, qmin, qmax, fi).
    """
    qmin = int(q_signed.min())
    qmax = int(q_signed.max())
    K = qmax - qmin + 1
    counts = np.bincount(q_signed - qmin, minlength=K).astype(np.float64)
    mx = counts.max()
    # q^3 / 94^3 gives dynamic range 94^3 = 830,584!
    fq = np.clip(np.round((counts / mx) ** (1.0 / 3.0) * 94.0), 0, 94).astype(np.uint8)
    fq[(counts > 0) & (fq == 0)] = 1
    rf = fq.astype(np.float64) ** 3
    fi = np.floor(rf / rf.sum() * M).astype(np.int64)
    fi[(rf > 0) & (fi == 0)] = 1
    idx_max = int(np.argmax(fi))
    fi[idx_max] += M - int(fi.sum())
    assert fi.sum() == M
    f_bytes = make_b95_bytes_safe(fq)
    digits = rans_encode_b95(q_signed - qmin, fi, M=M)
    s_bytes = make_b95_bytes_safe(digits)
    # Verify exact decode
    dd = np.frombuffer(s_bytes, dtype=np.uint8)
    dd = np.where(dd < 32, 34, dd) - 32
    rec = rans_decode_b95(dd, len(q_signed), fi, M=M) + qmin
    assert np.array_equal(q_signed, rec)
    return f_bytes, s_bytes, qmin, qmax, fi


if __name__ == "__main__":
    # Quick benchmark with realistic sparse+Laplace neural weights
    rng = np.random.default_rng(0)
    w = rng.laplace(0.0, 2.5, size=18000)
    w[rng.random(18000) < 0.35] = 0.0  # 35% pruned zeros
    q = np.clip(np.round(w), -31, 31).astype(np.int32)
    f_b, s_b, rad, fi = pack_rans_centered_int(q)
    vals, cnts = np.unique(q, return_counts=True)
    ps = cnts / cnts.sum()
    H = -np.sum(ps * np.log2(ps))
    print(f"n={len(q)} rad={rad} entropy={H:.3f} b/w | ideal={len(q)*H/math.log2(95):.1f} B | "
          f"freq={len(f_b)} B + stream={len(s_b)} B = {len(f_b)+len(s_b)} B "
          f"({(len(f_b)+len(s_b))*math.log2(95)/len(q):.3f} b/w)")
    # Verify tiny standalone decoder code size
    decoder_code = (
        'def D(f,s,n,R,M=4096,B=95):\n'
        ' L=B**3//M*M;u=lambda t:where(t<32,34,t)-32;g=u(frombuffer(f,"u1"))[:R+1].astype("d")**3\n'
        ' g=r_[g[:0:-1],g];F=floor(g/g.sum()*M).astype("i");F[(g>0)&(F<1)]=1;F[R]+=M-F.sum()\n'
        ' C=[0];T=[]\n'
        ' for k,v in enumerate(F):C+=[C[-1]+int(v)];T+=[k]*int(v)\n'
        ' b=u(frombuffer(s,"u1"));p=4;x=0\n'
        ' for c in b[:4]:x=x*B+int(c)\n'
        ' o=[]\n'
        ' for _ in range(n):\n'
        '  q,r=divmod(x,M);k=T[r];o+=[k-R];x=q*int(F[k])+r-C[k]\n'
        '  while x<L and p<len(b):x=x*B+int(b[p]);p+=1\n'
        ' return array(o,"f")\n'
    )
    print(f"Standalone decoder size: {len(decoder_code)} B")
    ns = {}
    exec("from numpy import*\n" + decoder_code, ns)
    out = ns["D"](f_b, s_b, len(q), rad)
    print("Standalone decoder exact match:", np.array_equal(out, q.astype(np.float32)))
