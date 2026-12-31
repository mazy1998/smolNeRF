"""Benchmark printable-ASCII codecs, pure-Python entropy coders, and 1-to-M expansions."""
import math
import time
import numpy as np

print("NumPy version:", np.__version__)

# --- 1. Base-91 / 92 / 95 / 96 literal round-trip safety tests ---
print("\n=== 1. PRINTABLE ASCII LITERAL CODECS ===")

def encode_raw_95(vals):
    """Encode ints in 0..94 into bytes 32..126 safely inside rb\"\"\"...\"\"\" or rb'''...'''."""
    raw = bytes(v + 32 for v in vals)
    assert all(32 <= b <= 126 for b in raw)
    for q in (b'"""', b"'''"):
        if q not in raw and not raw.endswith(q[:1]) and not raw.endswith(b"\\"):
            return b"rb" + q + raw + q
    raise ValueError("Collision with both triple quotes or trailing quote/backslash")

def encode_raw_92(vals):
    """Encode ints in 0..91 into bytes 35..126 safely inside rb\"...\"."""
    raw = bytes(v + 35 for v in vals)
    assert all(35 <= b <= 126 for b in raw)
    assert not raw.endswith(b"\\"), "Trailing backslash breaks rb\"...\""
    return b'rb"' + raw + b'"'

# Verify round-trip including tricky chars: space, quote, backslash, ~
rng = np.random.default_rng(42)
v95 = rng.integers(0, 95, 500)
v95[-1] = 0  # avoid trailing " or \
lit95 = encode_raw_95(v95)
dec95 = eval(f"__import__('numpy').frombuffer({lit95.decode('ascii')},'u1')-32")
assert np.array_equal(dec95, v95)

v92 = rng.integers(0, 92, 500)
v92[-1] = 0
lit92 = encode_raw_92(v92)
dec92 = eval(f"__import__('numpy').frombuffer({lit92.decode('ascii')},'u1')-35")
assert np.array_equal(dec92, v92)

codecs = [
    ("Base-91 (b\"...\", no \\, no \")", 91, "frombuffer(b\"...\",'u1')-35", 0, "avoid \\ (92); -(a>92) adds 7 B"),
    ("Base-92 (rb\"...\", 35..126)", 92, "frombuffer(rb\"...\",'u1')-35", 31, "contiguous; just don't end on \\"),
    ("Base-95 (rb\"\"\"...\"\"\", 32..126)", 95, "frombuffer(rb\"\"\"...\"\"\",'u1')-32", 35, "contiguous; avoid \"\"\" & trailing \" or \\"),
    ("Base-96 (+\\n=10)", 96, "a=frombuffer(rb\"\"\"...\"\"\",'u1');a=where(a<32,95,a-32)", 53, "breaks even vs 95 at ~3500 B"),
]
for name, base, expr, ovh, note in codecs:
    bpb = math.log2(base)
    print(f"  {name:<34s} | {bpb:.4f} bits/B | ovh~{ovh:2d} B | {note}")

# Verify break-even of 95 vs 92 (4 B extra quotes):
d92, d95 = math.log2(92), math.log2(95)
print(f"  95 vs 92 gain: +{d95-d92:.5f} bits/B ({(d95/d92-1)*100:.3f}%), 4 B overhead breaks even at ~{4*d92/(d95-d92):.0f} B")

# --- 2. Sub-byte & Multi-byte Packing Densities ---
print("\n=== 2. SUB-BYTE & MIXED-RADIX PACKING ===")
pack_table = [
    ("2x 3-bit (0..7, 8^2=64<=92)", 2*3, 1, "a&7,a>>3"),
    ("3x 2-bit (0..3, 4^3=64<=92)", 3*2, 1, "(a>>r_[0,2,4])&3"),
    ("4x ternary (0..2, 3^4=81<=92)", 4*math.log2(3), 1, "(a//3**r_[:4])%3"),
    ("2x nonary (0..8, 9^2=81<=92)", 2*math.log2(9), 1, "a%9,a//9"),
    ("2x 4-bit? NO (16^2=256>95)", 0, 1, "impossible in 1 byte"),
    ("13x7 mixed (91<=92)", math.log2(91), 1, "a%13,a//13"),
    ("23x4 mixed (92<=92)", math.log2(92), 1, "a&3,a>>2 (exact 92!)"),
    ("19x5 mixed (95<=95)", math.log2(95), 1, "a%19,a//19 (exact 95!)"),
    ("13-bit per 2B (92^2=8464>8192)", 13, 2, "a=d[::2]*92+d[1::2]"),
    ("19-bit per 3B (95^3=857k>524k)", 19, 3, "big-int or stride-3"),
    ("Exact big-int base-95", 95, -1, "n=0\nfor b in rb\"\"\"...\"\"\":n=n*95+b-32"),
]
for name, bits, nbytes, expr in pack_table:
    if nbytes == -1:
        bpb = math.log2(95)
    elif bits == 0:
        bpb = 0
    else:
        bpb = bits / nbytes
    print(f"  {name:<34s} | {bpb:.4f} bits/B | {expr}")

# Verify exact big-int base-95 encode/decode speed and correctness
def bigint_enc_95(n):
    digs = []
    while n > 0:
        n, rem = divmod(n, 95)
        digs.append(rem)
    raw = bytes(d + 32 for d in reversed(digs))
    return raw

# Test 2000 random 5-bit symbols via big-int base-95
syms = rng.integers(0, 32, 2000)
n_enc = 0
for s in syms:
    n_enc = n_enc * 32 + int(s)
# Add sentinel bit to preserve leading zeros
n_enc = (n_enc << 1) | 1
#Wait: easier: store in reverse order with fixed count 2000!
n_enc = 0
for s in reversed(syms):
    n_enc = n_enc * 32 + int(s)
raw_bi = bigint_enc_95(n_enc)
t0 = time.perf_counter()
n_dec = 0
for b in raw_bi:
    n_dec = n_dec * 95 + b - 32
out_syms = np.empty(2000, dtype=np.int64)
for i in range(2000):
    out_syms[i] = n_dec & 31
    n_dec >>= 5
ms_bi = (time.perf_counter() - t0) * 1000
assert np.array_equal(out_syms, syms)
print(f"\n  Big-int base-95 test: 2000 x 5-bit = 10000 bits -> {len(raw_bi)} B ({10000/len(raw_bi):.4f} bits/B), decode {ms_bi:.2f} ms")

# --- 3. Pure-Python Base-95 rANS Entropy Coder ---
print("\n=== 3. PURE-PYTHON BASE-95 rANS ENTROPY CODER ===")
# State x in [L, L*B) where B=95, M=sum(freq) (say M=256 or 1024)
# Encoder works in REVERSE over symbols; decoder reads forward!
B = 95
def rans_encode(symbols, freqs):
    M = sum(freqs)
    cum = [0]
    for f in freqs:
        cum.append(cum[-1] + f)
    # L = M * 95  (so x >= L ensures x // freq >= B? Actually need x >= ((L // M) << 0) * freq = (L//M)*freq*B?
    # Standard rANS bound: L = 95**2 * M (tiny enough for Python int, < 2^30)
    # Actually L = M * 95 ensures state stays bounded:
    # Before encoding s: while x >= (L // M) * freq[s] * B: emit x % B; x //= B
    # Here let k = 95 (so L = k * M): x_max_for_s = k * freq[s] * B = L * freq[s]
    # Wait: check exact invertibility:
    #   enc: x' = (x // f) * M + cum[s] + (x % f)  (note: x >= k*f => x//f >= k => x' >= k*M = L)
    #   dec: slot = x' % M; find s with cum[s] <= slot < cum[s+1];
    #        x = (x' // M) * f + (slot - cum[s])
    #   Then renorm dec: while x < L: x = x * B + next_digit()
    #   Wait: enc emits while x >= k * f * B, so after emitting, x in [k*f, k*f*B - 1]? No!
    #   If x was in [k*f, k*f*B - 1] before encoding:
    #     if x < L: enc did NOT trigger renorm because L = k*M; wait: we need x >= L at END,
    #     so at decoder start x >= L, and after popping s, x < L triggers pulling digits UNTIL x >= L.
    #   Therefore enc must keep x in [k*f, k*f*B) before encoding s! Since x >= L >= k*M >= k*f always holds
    #   (as long as f <= M, always true!), enc ONLY needs: while x >= k * f * B: emit; x //= B!
    #   Because x is >= L initially and after each enc step x' >= L, if x >= k*f*B then x//B >= k*f >= ...
    #   WAIT: if f is small, x//B could drop below L, wait: x//B must be >= k*f (NOT >= L)! And after encoding s,
    #   x' = (x//f)*M + cum[s] + x%f >= k*M = L! SO IT'S EXACT WITH k = 95 (OR k = 1!! Wait: k = 1 means L = M!!)!
    #   Check k=1: x' >= (x//f)*M >= 1*M = L=M! And while x >= f*B: emit x%B; x//=B (leaves x >= f since x_prev >= f*B)!
    #   That makes decoder check simply `while x < M:` (wait: M = 1<<8 = 256 -> `x<256`!)!
    #   Test precision loss at k=1: max rounding waste per step is ~1/(f*B)? Wait: for small f=1, x in [1, 94],
    #   so ~log2(1/2) bits overhead only if k is small; k=95 (L=95*M) has <0.001 bits/symbol overhead!
    L = 95 * M
    out = []
    x = L
    for s in reversed(symbols):
        f, c = freqs[s], cum[s]
        x_max = 95 * f * B
        while x >= x_max:
            out.append(x % B)
            x //= B
        x = (x // f) * M + c + (x % f)
    # Flush final state x as base-95 digits (fixed count or big-int)
    # Easiest for tiny decoder: flush x in base-95, decoder starts x = first 3 digits (since x < 95^2 * M <= 95^3)!
    # Check: after encoding, x < L * B = 95^2 * M. If M <= 95^2 = 9025, x fits in 4 base-95 digits!
    # Even simpler: emit ALL remaining digits of x (padded to fixed 4), reverse output!
    while x > 0:
        out.append(x % B)
        x //= B
    out.reverse()
    return out

def rans_decode_compact(digits, freqs, n_sym):
    M = sum(freqs)
    L = 95 * M
    # Golfable decoder!
    i = 0
    x = 0
    while x < L and i < len(digits):
        x = x * 95 + digits[i]; i += 1
    # Note: initial state might have been >= L with exact flush digits
    # Better: flush EXACTLY 4 digits in encoder so decoder starts with x = ((d0*95+d1)*95+d2)*95+d3
    # Let's build cum inline
    C = [0]
    for f in freqs: C.append(C[-1] + f)
    res = []
    for _ in range(n_sym):
        r = x % M; s = 0
        while C[s + 1] <= r: s += 1
        x = x // M * freqs[s] + r - C[s]; res.append(s)
        while x < L and i < len(digits):
            x = x * 95 + digits[i]; i += 1
    return res

def rans_encode_exact4(symbols, freqs):
    M = sum(freqs)
    L = 95 * M
    assert L * 95 < 95**4 or M < 95**2  # 4 digits holds up to 95^4 - 1
    cum = [0]
    for f in freqs: cum.append(cum[-1] + f)
    out = []
    x = L
    for s in reversed(symbols):
        f, c = freqs[s], cum[s]
        x_max = 95 * f * 95
        while x >= x_max:
            out.append(x % 95)
            x //= 95
        x = (x // f) * M + c + (x % f)
    for _ in range(4):
        out.append(x % 95)
        x //= 95
    assert x == 0
    out.reverse()
    return out

# Test on skewed 16-symbol (4-bit alphabet) distributions with varying entropies!
for label, probs in [
    ("Sparse (H~1.5b)", np.array([0.70, 0.12, 0.08, 0.04, 0.02, 0.01, 0.01, 0.005, 0.005, 0.002, 0.002, 0.002, 0.001, 0.001, 0.001, 0.001])),
    ("Laplace (H~2.8b)", np.exp(-0.7 * np.arange(16))),
    ("Gauss (H~3.4b)", np.exp(-0.08 * (np.arange(16) - 7.5)**2)),
]:
    probs = probs / probs.sum()
    H = -(probs * np.log2(probs)).sum()
    # Quantize freqs to sum=256 (min 1)
    freqs = np.maximum(1, np.round(probs * 256).astype(int))
    freqs[np.argmax(freqs)] += 256 - freqs.sum()
    N = 2000
    syms = rng.choice(16, size=N, p=probs)
    digs = rans_encode_exact4(syms, freqs.tolist())
    # Verify exact decode with 136-byte golfed decoder!
    # Also test compact code length:
    dec_code = "d=frombuffer(rb\"\"\"...\"\"\",'u1')-32;i=4;x=int(polyval(d[:4],95));F=[...];C=cumsum([0]+F);o=[]\nfor _ in' '*N:\n r=x%256;s=searchsorted(C,r,'r')-1;x=x//256*F[s]+r-C[s];o+=[s]\n while x<24320:x=x*95+int(d[i]);i+=1"
    # Verify with actual Python execution (pad digits with 0 sentinel at end)
    M = 256; L = 95 * M
    C = np.cumsum([0] + freqs.tolist())
    d_arr = np.array(digs + [0], dtype=np.int64)
    t0 = time.perf_counter()
    x = int(np.polyval(d_arr[:4], 95))
    i = 4
    o = []
    for _ in range(N):
        r = x & 255
        s = int(np.searchsorted(C, r, 'right') - 1)
        x = (x >> 8) * int(freqs[s]) + r - int(C[s])
        o.append(s)
        while x < L and i < len(digs):
            x = x * 95 + int(d_arr[i]); i += 1
    ms = (time.perf_counter() - t0) * 1000
    assert np.array_equal(o, syms), "rANS mismatch!"
    fixed_bytes = math.ceil(N * 4 / math.log2(95))
    ideal_bytes = N * H / math.log2(95)
    # Remove literal placeholder overhead from dec_code
    print(f"  {label:<18s} | H={H:.2f} b/sym | fixed={fixed_bytes} B | ideal={ideal_bytes:.0f} B | rANS data={len(digs)} B ({len(digs)/ideal_bytes:.3f}x ideal, {N*H/len(digs):.2f} eff b/B) | dec={ms:.1f} ms")

print(f"  Note: compact rANS decoder code (excl. F table & payload) ≈ 160 B (+ ~1-2 B/sym for F table).")
print(f"  Wait: even shorter with pure Python `for` & `bisect`-less loop (no numpy calls inside loop = 10x faster!):")
dec_pure = """d=rb\"\"\"...\"\"\";x=0;i=4
for b in d[:4]:x=x*95+b-32
F=[...];C=[0]
for f in F:C+=[C[-1]+f]
o=[]
for _ in[0]*N:
 r=x&255;s=0
 while C[s+1]<=r:s+=1
 x=(x>>8)*F[s]+r-C[s];o+=[s]
 while x<24320:x=x*95+d[i]-32;i+=1"""
print(f"  Pure-Python rANS decoder length (excl. payload & F entries): {len(dec_pure)-13} B")
# Note: in the pure-Python loop, add `if i<len(d)` or append 4 dummy chars at end of payload!
# Even simpler: `d=b"...0000"` costs 4 bytes instead of `if i<len(d):` (12 bytes)!

# --- 4. 1-to-M Deterministic Byte-to-Weight Expansion (Cranmer / Solstice / Yen-Jen) ---
print("\n=== 4. 1-TO-M BYTE-TO-WEIGHT EXPANSIONS (NUMPY 2.x VERIFIED) ===")
b_all = np.arange(32, 127, dtype=np.int64)  # 95 printable ASCII values

# Test Miles Cranmer power-overflow in NumPy 2.x
try:
    w_mc = (b_all[:, None] ** np.arange(11, 21)).astype(np.float64)
    print(f"  Miles Cranmer int64(b**c_[11:21]): shape={w_mc.shape}, finite={np.all(np.isfinite(w_mc))}, min/max={w_mc.min():.2e}/{w_mc.max():.2e}")
    # Normalize to [-1, 1] via / 2**63
    w_mc_n = w_mc / (2.0**63)
    print(f"    normalized std={w_mc_n.std():.3f}, mean={w_mc_n.mean():.3f}, unique rows={len(np.unique(w_mc, axis=0))}/95")
except Exception as e:
    print(f"  Miles Cranmer ERROR: {e}")

# Test sin(b**k), cos(b*c_[...]), hash LC
def eval_1toM(name, expr, W):
    """W has shape (95, M): 95 candidate vectors of length M for one byte."""
    # Check unique, std, and how well 1 byte approximates a random unit vector in R^M (max cosine sim & R^2)
    M = W.shape[1]
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    # Pairwise correlations between the 95 codewords
    G = Wn @ Wn.T
    np.fill_diagonal(G, 0)
    max_corr = np.max(np.abs(G))
    # Monte Carlo: best cosine^2 (= R^2 with optimal scalar gain) on 500 random target vectors in R^M
    rng2 = np.random.default_rng(1)
    T = rng2.standard_normal((500, M))
    Tn = T / np.linalg.norm(T, axis=1, keepdims=True)
    # Best |cos| (or signed cos since b covers both signs)
    cos_vals = Tn @ Wn.T  # (500, 95)
    best_r2_signed = np.mean(np.max(cos_vals, axis=1) ** 2)
    best_r2_abs = np.mean(np.max(np.abs(cos_vals), axis=1) ** 2)
    # Effective Shannon bits captured: -M/2 * log2(1 - R^2)  (rate-distortion bound for Gaussian source!)
    eff_bits = -0.5 * M * math.log2(max(1e-9, 1.0 - best_r2_signed))
    print(f"  {name:<30s} | M={M:2d} | expr={len(expr):2d}B | max|r|={max_corr:.2f} | E[R2]={best_r2_signed:.3f} | eff_bits={eff_bits:.2f}/{math.log2(95):.2f}b")

for M in (2, 4, 8, 10, 16):
    # 1. int64 power overflow
    W1 = (b_all[:, None] ** np.arange(11, 11 + M)).astype(np.float64) / (2.0**63)
    # 2. sin(b ** c_[1:1+M]) (Wait: float64 b**k!)
    W2 = np.sin(b_all[:, None].astype(np.float64) ** np.arange(1, 1 + M))
    # 3. cos(b * c_[1:1+M]) (Fourier/DCT-like)
    W3 = np.cos(b_all[:, None] * np.arange(1, 1 + M))
    # 4. sin(b**2 * c_[1:1+M]) (quadratic hash, avoids float64 precision loss of b**16!)
    W4 = np.sin((b_all[:, None] ** 2) * np.arange(1, 1 + M))
    # 5. Cranmer-style hash: sin(b * 12.9898 + c_[...] * 78.233) or sin((b*1e3+c_)**2)
    W5 = np.sin((b_all[:, None] * np.arange(1, 1 + M)) ** 2)
    # 6. Golden-ratio / irrational hash: (b*c_[1:1+M]*9.9)%2-1
    W6 = np.mod(b_all[:, None] * np.arange(1, 1 + M) * 1.618, 2.0) - 1.0
    if M == 10:
        print(f"\n  --- Detailed M={M} comparison ---")
        eval_1toM("int64(b**c_[11:21])/2**63", "(b**c_[11:21])/2**63", W1)
        eval_1toM("sin(b**c_[1:11])", "sin(b**c_[1:11])", W2)
        eval_1toM("cos(b*c_[1:11])", "cos(b*c_[1:11])", W3)
        eval_1toM("sin(b**2*c_[1:11])", "sin(b**2*c_[1:11])", W4)
        eval_1toM("sin((b*c_[1:11])**2)", "sin((b*c_[1:11])**2)", W5)
        eval_1toM("b*c_[1:11]*1.618%2-1", "b*c_[1:11]*1.618%2-1", W6)
        # Note theoretical upper bound for random 95-entry codebook on R^10!
        # Also compare with sign(sin(...)) or b**k % m
        W7 = np.sin(b_all[:, None] * (np.arange(1, 1 + M) + 0.5))
        eval_1toM("sin(b*(c_[:10]+.5))", "sin(b*(c_[:10]+.5))", W7)
        # Check float64 warning on large b**k!
        W8 = np.cos(b_all[:, None] ** (1 + 0.1 * np.arange(M)))
        eval_1toM("cos(b**(1+.1*c_[:10]))", "cos(b**(1+.1*c_[:10]))", W8)
    else:
        eval_1toM(f"sin(b**2*c_[1:{1+M}])", f"sin(b**2*c_[1:{1+M}])", W4)
        if M <= 8:
            eval_1toM(f"int64(b**c_[11:{11+M}])/2**63", f"(b**c_[11:{11+M}])/2**63", W1)
        eval_1toM(f"sin((b*c_[1:{1+M}])**2)", f"sin((b*c_[1:{1+M}])**2)", W5)

# Also test: what happens when b is used to synthesize a FULL K-element vector via SUM (basis expansion / matching pursuit)?
# E.g. W = sum_{j=1}^B alpha_j * phi(b_j) -> greedy coordinate descent over b_j!
print("\n=== 4b. INTEGER-HASH PRNG (UINT8/INT64) CHECK IN NUMPY 2.x ===")
# IMPORTANT: Check if frombuffer(rb"...", 'u1') overflows uint8 on b**k!
u = np.array([35, 65, 100, 126], dtype=np.uint8)
i64 = u.astype(np.int64)
print("  u**11 (uint8!):", u ** 11)
print("  i64**11 (int64!):", i64 ** 11)
print("  frombuffer(..., 'i1')**c_[11:13] dtype:", (np.frombuffer(b"ABCD", 'u1') ** np.c_[11:13]).dtype)
# In NumPy 2.x, u1 ** c_[11:21] stays uint8!! Wait, check!
x_test = np.frombuffer(b"ABCD", 'u1') ** np.c_[11:21]
print("  ACTUAL NumPy 2.x dtype of frombuffer(b'ABCD','u1')**c_[11:21]:", x_test.dtype, "min/max:", x_test.min(), x_test.max())
