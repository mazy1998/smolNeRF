# smolNeRF Pure-NeRF Code-Golf & Bit-Pack Templates

All snippets verified on `data/train_data.npz` (NumPy 2.5.4, Python 3.12.4) and checked against `eval.py` AST rules.
Use `from numpy import*` (20 B) at module top to eliminate all `np.` prefixes.

## eval.py Rules (Summary)
- Printable ASCII only: bytes `32..126` plus `\n` (10). No `\r`, no UTF-8.
- Imports: **ONLY** `numpy` (`import numpy...`, `from numpy import...`).
- Forbidden names: `open, exec, eval, compile, __import__, getattr, setattr, delattr, globals, locals, vars, breakpoint, input, memoryview`, and any `__*` attribute.
- Must define `r(p, f)` -> `(100, 100, 3)` finite float array in `< 10 s/frame`.
- **Note on `eval.py` timing**: module-level decoding runs ONCE at import time, outside `r(p, f)` timing.

---

## 1. Key Dataset Priors (Verified on `train_data.npz`)
- **Background**: exact black `(0, 0, 0)`. (`eval.py` black baseline = 11.19 dB; train mean = 10.80 dB).
- **Focal**: `f = 138.8888789 ≈ 1250/9 = 100/0.72` (`100/f = 0.72000005`).
- **Camera radius**: constant `4.0311284` (upper hemisphere, `cam_z ∈ [0.51, 4.03]`).
- **Visual hull bbox**: `x ∈ [-0.6, 0.6]`, `y ∈ [-1.1, 1.1]`, `z ∈ [-0.5, 1.0]`.
- **Tight unnormalized ray `t` range**: **`[2.839, 5.330]`** (Euclidean dist `[2.841, 5.330]`).
  Using `linspace(2.8,5.4,N)` saves **35%** of samples vs `[2, 6]` for the same step size!
- **X-mirror symmetry (`x -> -x`)**:
  - 3D visual hull X-mirror IoU = **`0.8825`** (shift = `0.00` exact!), vs Y = `0.520`, Z = `0.280`.
  - Front/back views (0, 46, 48, 61, 67): mask IoU **`0.956–0.989`**, self-hflip PSNR **`22.1–24.6 dB`**.
  - Adding `abs(x)` inside a coordinate MLP costs **4 bytes** (`abs(` + `)`) and halves geometric/albedo capacity needed!
- **Global directional sun shading (`R² = 0.9352`!)**:
  - Mean foreground brightness fits `0.3524 + 0.0892*cx - 0.1080*cy + 0.1309*cz` (`c = p[:3,3]/4.0311`), residual std `0.0247` (down from `0.0972`).
  - Correcting mirror pairs `(87,99)` and `(22,23)` by a scalar factor raises mirror PSNR **+1.95 dB** (18.9→20.9) and **+1.02 dB** (19.2→20.2).
  - Even better: multiply output RGB by `(1 + p[:3,3]@v)` (~12 B) or pass `p[:3,3]` / `abs(x)` with signed `x` residual into the final color layer!

---

## 2. Exact OpenGL Camera Ray Generators

| Variant | Body B | Total B | Max err | ms/fr | Snippet |
|---|---:|---:|---:|---:|---|
| Precomp `mgrid` outside `r` (unnorm `(100,100,3)`) | **49** | 104 | `0.00e+00` | 0.27 | `y,x=mgrid[-50:50,-50:50]` / `def r(p,f):d=array([y,-x,y*0-f]).T/f@p[:3,:3].T` |
| Inline `mgrid` (unnorm `(100,100,3)`) | 74 | 104 | `0.00e+00` | 0.31 | `y,x=mgrid[-50:50,-50:50];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T` |
| Precomp `d_cam` const `f=138.89` (unnorm) | **27** | 118 | `3.86e-06` | 0.25 | `D=array([y,-x,y*0-138.89]).T/138.89` / `d=D@p[:3,:3].T` |
| Flat `(10000,3)` `R@flat` (unnorm) | 88 | 118 | `2.22e-16` | 0.29 | `x,y=mgrid[-50:50,-50:50];d=(p[:3,:3]@array([y,-x,y*0-f]).reshape(3,-1)).T/f` |
| Normalized rays `(100,100,3)` | 98 | 128 | `1.36e-07` | 0.42 | `d=array([y,-x,y*0-f]).T;d=d/linalg.norm(d,2,-1,1)@p[:3,:3].T` |

**Note on `o` and `x`:**
- `o = p[:3,3]` (9 B), sample points along ray:
  - `x = p[:3,3] + d[:,:,None] * linspace(2.8,5.4,N)[:,None]` (52 B) -> shape `(100,100,N,3)`.
  - Flat memory-friendly chunk/loop over depth `t` (often MUCH faster & smaller peak RAM!):
    `for t in linspace(2.8,5.4,N):x=p[:3,3]+d*t` (40 B) -> evaluates `(100,100,3)` slice at a time!
- **Note on unnormalized `d`**: `||dirs||` ranges `1.00` (center) to `1.12` (corner; `1.00–1.08` on object). Either multiply `s *= sqrt((d*d).sum(-1))` or fold `dt * ||d||` directly into the learned density during training (saves ~20 B, negligible error).
- **Combined camera + X-mirror + sample points (exact)**:
  ```python
  from numpy import*
  y,x=mgrid[-50:50,-50:50]
  def r(p,f):
   d=array([y,-x,y*0-f]).T/f@p[:3,:3].T
   X=p[:3,3]+d[:,:,None]*linspace(2.8,5.4,N)[:,None]
   # X[...,0] = abs(X[...,0])  # optional exact X-mirror (keep signed copy for sun!)
  ```

---

## 3. Exact NeRF Volumetric Raymarcher (Black Background)

Let `s = sigma * dt >= 0` of shape `(100, 100, N)` and `c` in `[0, 1]` of shape `(100, 100, N, 3)`:

| Variant | Bytes | Max err | ms | Snippet |
|---|---:|---:|---:|---|
| **Shortest vectorized** | **54** | `1.03e-07` | 6.8 | `(-diff(exp(-cumsum(s,-1)),1,-1,1)[...,None]*c).sum(-2)` |
| Vectorized `expm1` (no `diff`) | 55 | `3.59e-07` | 7.9 | `((exp(-cumsum(s,-1)+s)*-expm1(-s))[...,None]*c).sum(-2)` |
| Back-to-front loop (low RAM!) | 57 | `2.28e-07` | 6.3 | `o=0` / `for k in range(N)[::-1]:e=exp(-s[k]);o=o*e+c[k]*(1-e)` |
| **Fastest vectorized (`einsum`)** | 61 | `1.03e-07` | **4.7** | `einsum('...i,...ic->...c',-diff(exp(-cumsum(s,-1)),1,-1,1),c)` |
| **Front-to-back early-free loop** | 59 | `2.28e-07` | ~6 | `o=0;T=1` / `for t in linspace(2.8,5.4,N):...;e=exp(-s);o+=T*(1-e)*c;T*=e` |

**Why `-diff(exp(-cumsum(s,-1)),1,-1,1)` is exact:**
`np.diff(exp(-cumsum(s,-1)), n=1, axis=-1, prepend=1)` produces `[e^{-s_0}-1, e^{-s_0-s_1}-e^{-s_0}, ...]`.
Negating gives `[1-e^{-s_0}, e^{-s_0}(1-e^{-s_1}), ...] = T_i * alpha_i` — exact NeRF compositing with black background!

**Shortest exact NeRF volume renderer in Python (BACK-TO-FRONT, ZERO `T` — saves -10 B over front-to-back!):**
```python
o=0
for t in r_[5.3:2.8:32j]:
 # s: (100,100,1), c: (100,100,3)
 e=exp(-s);o=o*e+(1-e)*c
return o
```
- Verified **0.000 dB difference** vs front-to-back! In our submission: `e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))` (**-10 B** vs keeping `T`, deletes `T=1`, `T*`, `T*=e`!).
- Also use **`'B'`** instead of **`'u1'`** inside `frombuffer(..., 'B')` (`-1 B`) and omit trailing `\n` (`-1 B`).
- **Single-matrix `(H+9, H)` zero-reshape TiedSIREN layout** (ZERO `.reshape()`/`split()` boilerplate — verified **`637 B, 20.396 dB`** at `H=12, L=5`!):
  `q=frombuffer(rb"...",'B').reshape(H+9,H)/23-3.5` (exact `80.5/23 = 3.5` for `rb"..."` 92-level, range `[-1.98, +1.98]`, `-1 B`!).
  Row `0`=`b0`, `1:4`=`W0`, `4`=`bh`, `5:5+H`=`Wh`, `5+H:`=`Wo.T`.
  - Forward: `h=g=sin(X@q[1:4]*2+q[0])`, `for _ in' '*L:h=sin(h@q[5:5+H]+q[4]+g)`, `u=h@q[5+H:].T`.

**Sun shading suffix (R²=0.9352):**
- Global pose-dependent gain (18 B): `*(.85+p[:3,3]@v)` where `v` is 3 learned floats (e.g. `[.06,-.07,.08]`, trained jointly).
- Or clip at return: `clip(o,0,1)` (only needed if raw output can leave `[0,1]`; sigmoid/exp-free outputs save bytes if bounded).

---

## 4. Printable-ASCII Codecs & Packing Density

| Codec | Density (bits/B) | Overhead | Snippet / Safety |
|---|---:|---:|---|
| Base-91 `b"..."` (no `"`, no `\`) | 6.5078 | ~31 B | Avoid `\` (92); `-(a>92)` adds +7 B |
| **Base-92 `rb"..."` (`35..126`)** | **6.5236** | **31 B** | `frombuffer(rb"...",'u1')-35` — contiguous! Just don't end on `\` |
| **Base-95 `rb"""..."""` (`32..126`)** | **6.5699** | **35 B** | `frombuffer(rb"""...""",'u1')-32` — contiguous! Avoid `"""`, trailing `"`, trailing `\` (fallback `rb'''...'''`) |
| Base-96 (`+\n`) | 6.5850 | ~53 B | Breaks even vs base-95 at ~3,500 B |

**95 vs 92 break-even**: `+0.04629 bits/B` (+0.710%), +4 B quote overhead → **base-95 wins past ~564 B payload**.

### Sub-Byte & Mixed-Radix Packing (Zero Python Loops!)
| Packing | bits/B | Vectorized NumPy decode (`a` in `0..91` or `0..94`) |
|---|---:|---|
| 2 × 3-bit (`8^2=64 ≤ 92`) | 6.0000 | `a&7,a>>3` |
| 3 × 2-bit (`4^3=64 ≤ 92`) | 6.0000 | `(a>>r_[0,2,4])&3` |
| 4 × ternary (`3^4=81 ≤ 92`) | 6.3399 | `(a//3**r_[:4])%3` |
| 2 × nonary (`9^2=81 ≤ 92`) | 6.3399 | `a%9,a//9` |
| 13 × 7 mixed (`91 ≤ 92`) | 6.5078 | `a%13,a//13` |
| **23 × 4 mixed (`92 ≤ 92`)** | **6.5236** | `a&3,a>>2` (exact!) |
| **19 × 5 mixed (`95 ≤ 95`)** | **6.5699** | `a%19,a//19` (exact!) |
| 13-bit per 2 B (`92^2=8464>8192`) | 6.5000 | `d[::2]*92+d[1::2]` |
| **Exact Big-Int Base-95** | **6.5699** | `n=0` / `for b in rb"""...""":n=n*95+b-32` (1.5 ms for 1523 B!) |

### Pure-Python Zero-Sentinel Base-95 rANS Entropy Decoder (~138 B logic!)
Beats `base64(zlib)` on raw entropy density (**6.57 effective bits of Shannon entropy per ASCII byte** vs base64's 6.00!) with **zero forbidden imports** and **zero sentinel bytes**:
```python
g=iter(rb"""<payload>""");x=0;F=[...];o=[]
for _ in[0]*N:
 while x<24320:x=x*95+next(g)-32
 r=x&255;s=c=0
 while c+F[s]<=r:c+=F[s];s+=1
 x=(x>>8)*F[s]+r-c;o+=[s]
```
- **Verified**: `M = sum(F) = 256`, `L = 95*256 = 24320`, encoder starts `x = L`, emits while `x >= 9025*F[s]`, flushes exactly 4 base-95 digits in reverse. Always exact (`L <= x_final < 95*L` mathematically guarantees `while x<24320` reads all 4 header digits and stops!).
- **Measured benchmarks** (N=2000, 16-symbol skewed stream):
  - Sparse (H=1.62 b/sym): fixed `1218 B` → rANS **`502 B`** (1.018× Shannon limit, saves **~560 B net**!).
  - Laplace (H=1.99 b/sym): fixed `1218 B` → rANS **`600 B`** (0.992× Shannon limit).
  - Decode speed: **2.0–2.5 ms** at import time.
- **Tip**: If `max(F) < 95`, pack `F` itself as `F=frombuffer(rb"...",'u1')-32` (~16 B instead of ~40 B)!

### Codebook / VQ Lookup
- `C[frombuffer(rb"...",'u1')-35]` (1-line, zero loops; `C` can be explicit or uniform `linspace(-s,s,92)` or **symmetric non-linear** `tan`/cubic/sinh `x**3`!).

---

## 5. 1-to-M Deterministic Byte-to-Weight Expansions
Inspired by:
- **Miles Cranmer (154 B MNIST)**: 57 learned bytes → 570 weights via `int64(b**c_[11:21])`.
- **SolsticeEm73365 (130 B Jelly)**: geometric canonicalization (`abs(x)` here!) + `sin(b**k)`.
- **Yen-Jen Wang (87 B Jelly = 43 B code + 44 B weights)**: 44 learned bytes → 440 weights via `cos(binomial(b, d+1))`.

**NumPy 2.5.4 Verified M=10 Benchmark** (95 printable-ASCII codewords per byte, greedy search over random unit target vectors in `R^10`):

| Expression | Expr B | `max\|r\|` | `E[R²]` | Eff bits / byte (of 6.57) | Notes |
|---|---:|---:|---:|---:|---|
| **`(b**c_[11:21])/2**63`** | 20 | 0.98 | **0.516** | **5.23** | **Best overall!** `uint8**int64` promotes to `int64` overflow in NumPy 2.5.4! Powers of 2 (`b=32,64,96`) collapse to exact `0` (free sparsity!) |
| `cos(b**(1+.1*c_[:10]))` | 22 | 0.94 | 0.513 | 5.19 | Smooth float64, no zero-collapse |
| **`sin(b**c_[1:11])`** | **16** | **0.93** | 0.509 | 5.13 | **Shortest & lowest correlation!** |
| `sin((b*c_[1:11])**2)` | 20 | 1.00 | 0.498 | 4.97 | Safe from float64 overflow |
| `sin(b*(c_[:10]+.5))` | 19 | 1.00 | 0.465 | 4.51 | Moderate correlation |
| `b*c_[1:11]*1.618%2-1` | 20 | 1.00 | 0.461 | 4.46 | Fast, no trig |
| `sin(b**2*c_[1:11])` | 18 | 1.00 | 0.438 | 4.16 | Slightly worse than `b**k` |
| `cos(b*c_[1:11])` | 15 | 1.00 | 0.381 | 3.46 | Avoid! Linear `b*k` mod `2π` creates collinear codewords |

**Key takeaway**: Each byte is still capped at `log2(95) = 6.57` bits of Shannon info. 1-to-M hash expansion shines when a layer is **overparameterized / redundant** (low bits/weight needed, e.g. `0.6–2.0` bits/weight for hidden layers of an MLP or random-Fourier basis), where storing a separate byte per weight is wasteful! For high-precision scalars (e.g. output layer / scales / biases), pack directly with base-95 or base-95 rANS.

**How to optimize**: Train continuous model (or low-rank/tied MLP) → initialize bytes by nearest-neighbor projection `argmax_b cos(w, phi(b))` → **run greedy coordinate descent over all 95 ASCII bytes** directly against validation/train MSE (with exact final raymarching)!
