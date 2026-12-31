# smolNeRF: Zero-Symmetry Printable-ASCII Neural Radiance Fields from 619 Bytes to 24.5 Kilobytes

**Mazeyar Moeini Feizabadi** · `mazy.moeini@gmail.com` · [github.com/mazy1998/smolNeRF](https://github.com/mazy1998/smolNeRF) · December 2026

> **PDF Version:** [paper/smolnerf_paper.pdf](smolnerf_paper.pdf) · **LaTeX Source:** [paper/smolnerf_paper.tex](smolnerf_paper.tex)

---

## Abstract

We present **smolNeRF**, a family of self-contained, printable-ASCII Python + NumPy programs that encode full 3D Neural Radiance Fields (NeRFs) on the Tiny-NeRF Lego benchmark (`100×100`) with **no external compression libraries** and **no object-symmetry priors** (no `abs(x)` mirroring). Under an audit counting every byte of the executable script — code, decoder, ray generator, volumetric raymarcher, and weights — we establish a five-rung zero-symmetry ladder spanning nearly **`40×`** in size (`1.60` orders of magnitude):

- **`619 B`** (`333 B` code + `286 B` weights) → **`20.85 dB`**
- **`997 B`** (`367 B` code + `630 B` weights) → **`22.40 dB`**
- **`2,375 B`** (`943 B` code + `1,432 B` weights) → **`24.28 dB`** *(fits inside **1 standard Version 36-L QR code**, `161×161` modules, `578 B` spare under Version 40-L's `2,953 B` max)*
- **`7,875 B`** (`1,194 B` code + `6,681 B` weights) → **`28.66 dB`** *(smaller than **1 mean test PNG**, `7,977 B`)*
- **`24,505 B`** (`1,234 B` code + `23,271 B` weights) → **`31.59 dB`** *(smaller than **1 raw RGB image**, `30,000 B`, and **`195×` smaller** by file size than Full ECCV 2020 NeRF's `800×800` fp32 weight-only reference)*

These results combine weight-tied recurrent SIRENs and ASCII-byte coordinate-descent polishing under 1 KB, standard HashedNets with a 22-byte directional gain near 2.5 KB, and untied `L=3/4` NeuS SDF MLPs with mixed-precision I/O, tie-free base-95 `rANS95` (**within `0.33%` of zero-order empirical entropy**), and back-to-front loop golf at Sub-PNG and Studio scales. Validated direct `±Δ/2` noise injection and random-probe Gauss–Newton curvature audits confirm a **`6.28×–7.16×` cross-layer quantization imbalance** on `r6_studio.py`.

![smolNeRF Pareto Frontier](figures/pareto_frontier.png)

---

## 1. Evaluation Protocol & Test-Set Disclosure

- **Dataset**: Tiny-NeRF Lego (`100×100`, `f = 138.888879 px`, radius `4.0311284`). Training uses 100 upper-hemisphere views (`data/train_data.npz`); evaluation uses 6 held-out views (`V100–V105`, elevations `7.13°–79.00°`).
- **Enforced mechanically by `eval.py`**: total `.py` byte count, printable ASCII `[32..126] + \n`, AST whitelist permitting only `numpy` (no `zlib`, `bz2`, `lzma`, `base64`, `pickle`, `math`, `os`, `open`, `exec`, `eval`, or dunder attributes), and `(100,100,3)` finite output in `< 10 s/frame`.
- **Enforced by protocol & source inspection**: zero `abs(` calls in Rounds 3–6, and all training/QAT/polishing strictly on `data/train_data.npz`.
- **Test-set reuse disclosure**: although no gradient, scale, or byte polish ever accesses `V100–V105`, all 91 candidate scripts were scored by `eval.py` and near-ties were resolved on those six views (e.g., retaining `r5_s1k_neus.py` at `22.40 dB` over `r6_s1k_neus.py` at `22.33 dB`). Architecture comparisons therefore use an internal `88/12` train/val split, and test PSNRs carry an estimated `±0.1 dB` six-view uncertainty caveat.
- **Size-only fp32 weight references**: Full ECCV 2020 NeRF (`4,766,752 B`, `800×800`, coarse+fine) and original `tiny_nerf` (`1,927,184 B`, `100×100`, single net) have no matched Table 1 PSNRs.

---

## 2. Methods

1. **Sub-1 KB — Weight-Tied Recurrent SIRENs + Back-to-Front NeuS**: One `H×H` matrix looped `8×` with saved input skip `g` (`H=13` at `619 B`; `H=21` at `997 B`), packed at 1 ASCII byte/weight (`q = b/40 - 2`). Adding a `+1.0` outside-SDF bias (`v = tanh(a+1)+1`, `E = min(1, u/v)`) gave `+0.76 dB` over unbiased sub-1 KB NeuS during training; 3-pass ASCII byte polishing on `train_data.npz` added `+0.63 dB` to reach `22.40 dB`.
2. **~2.4 KB — Standard HashedNets + Camera Gain + Big-Int Golf**: `r9_hash_2375b.py` (`2,375 B`, `24.28 dB`, bit-exact rewrite of `r6_hash_2500b.py`, `-150 B`, `max|Δ| = 0`) gathers `L=3, H=40` (`4,800` virtual weights, flat index `i ∈ {0..LH²-1}`) from `K=1,036` quantized 49-level symbols via `W_i = s_{(7919i + 104729) % K} · (2*((2654435761*i >> 16) & 1) - 1)`, decoded by a single base-95 mixed-radix big-integer loop (`[925]*204+[95]*240+[49]*1036`) plus the exact NeuS identity `v = 1 + exp(-5.052*s)` and a 22-byte camera-origin gain `*(1 + c@[.0174, -.0212, .0316])`. Fits in 1 Version 36-L QR code (`578 B` spare under Version 40-L's `2,953 B` max).
3. **Sub-PNG & Studio — Untied NeuS + Mixed I/O + Tie-Free `rANS95`**: Untied `L=3, H=50` (Sub-PNG) and `L=4, H=85` (Studio) sine MLPs with bounding-box culling (`[-0.68,-1.2,-0.62]` to `[0.68,1.2,1.06]`), 64 back-to-front NeuS steps, mixed `9,025/95` I/O, and tie-free `rANS95` driven by an **unnormalized** Gaussian kernel `w_j(τ) = exp(-0.5*(u_j/τ)^2)` (`τ=0.30` Studio, `τ=0.32` Sub-PNG). Minimum integer-boundary margins of `4000·w_j(τ)` are **`0.0247`** (Sub-PNG, bin 18) and **`0.000246`** (Studio, bin 43). Import + decode of `r6_studio.py` takes `38–46 ms` in pure NumPy. `--drop_mask` loop golf saves `154–231 B` with `4e-6` max pixel error.

![Qualitative Comparison Grid](figures/gt_comparison_grid.png)

---

## 3. Verified Results

| Model | Sym. | Total B | Code B | Weights B | Mean PSNR | Min–Max | vs. Full* | vs. Tiny* |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Full ECCV 2020 NeRF (fp32)* | none | 4,766,752 | — | 4,766,752 | — | — | `1×` | `0.4×` |
| Original `tiny_nerf` (fp32)* | none | 1,927,184 | — | 1,927,184 | — | — | `2.5×` | `1×` |
| *`r2_ultra_h8l9_27.py` (R2 ref)* | hard | 487 | 347 | 140 | 20.12 dB | 18.76–22.37 | 9,788× | 3,957× |
| *`r2_hifi_h18l8_d40_pol.py` (R2 ref)* | hard | 832 | 346 | 486 | 22.00 dB | 20.20–24.71 | 5,729× | 2,316× |
| *`hq_b24_2x3_s.py` (R2 ref)* | soft | 2,570 | 980 | 1,590 | 24.09 dB | 23.04–25.12 | 1,855× | 750× |
| *`hq_u42_l3_s.py` (R2 ref)* | soft | 7,266 | 1,170 | 6,096 | 27.39 dB | 26.70–27.97 | 656× | 265× |
| **`r3_nosym_20db.py`** (≥20 dB) | **none** | **619** | 333 | 286 | **20.85 dB** | 19.64–23.51 | **7,701×** | **3,113×** |
| **`r5_s1k_neus.py`** (<1 KB) | **none** | **997** | 367 | 630 | **22.40 dB** | 20.95–24.36 | **4,781×** | **1,933×** |
| **`r9_hash_2375b.py`** (1 QR) | **none** | **2,375** | 943 | 1,432 | **24.28 dB** | 23.18–25.93 | **2,007×** | **811×** |
| **`r6_subpng.py`** (<1 PNG) | **none** | **7,875** | 1,194 | 6,681 | **28.66 dB** | 27.85–29.17 | **605×** | **245×** |
| **`r6_studio.py`** (<1 raw) | **none** | **24,505** | 1,234 | 23,271 | **31.59 dB** | 30.94–32.08 | **195×** | **79×** |

*\*Size-only fp32 weight references (no code counted, no matched PSNR; Full NeRF is `800×800`). 1 mean test PNG = `7,977 B`; 1 raw image = `30,000 B`.*

Zero-symmetry surpasses Round 2 at `~2.5 KB` (`+0.19 dB`, `−45 B`), Sub-PNG (`+1.26 dB`, `+609 B`), and Studio; under 1 KB, removing `abs(x)` costs `20%–27%` more bytes (`619 B / 997 B` vs. `487 B / 832 B`) for `+0.74 / +0.40 dB` higher PSNR.

### Round 3 → Round 6 Zero-Symmetry Progression

| Round | `< 1 KB` | `~2.5 KB` | Sub-PNG | Studio |
|---|---|---|---|---|
| **R3** (Base) | 22.36 dB (964 B) | 23.00 dB (2,591 B) | 27.80 dB (7,790 B) | 31.10 dB (24,491 B) |
| **R4** (NeuS/rANS) | — | 23.38 dB (2,497 B) | 28.38 dB (7,789 B) | 31.20 dB (24,317 B) |
| **R5** (Polish/EMA) | **22.40 dB (997 B)** | 23.44 dB (2,525 B) | 28.47 dB (7,897 B) | 31.41 dB (24,283 B) |
| **R6** (Finale) | 22.33 dB (992 B) | 24.28 dB (2,525 B) | **28.66 dB (7,875 B)** | **31.59 dB (24,505 B)** |
| **R9** (Big-int golf) | — | **24.28 dB (2,375 B)** | — | — |
| **Best vs. R3** | **+0.05 dB** | **+1.28 dB** | **+0.85 dB** | **+0.49 dB** |

### Per-View Held-Out PSNR (dB)

| Model | V100 (79°) | V101 (47°) | V102 (47°) | V103 (28°) | V104 (7°) | V105 (27°) |
|---|---:|---:|---:|---:|---:|---:|
| 619 B | 19.87 | 19.64 | 20.57 | 21.00 | 23.51 | 20.53 |
| 997 B | 20.95 | 21.07 | 22.15 | 23.10 | 24.36 | 22.79 |
| 2,375 B | 23.58 | 23.18 | 23.68 | 24.80 | 25.93 | 24.52 |
| 7,875 B | 28.84 | 28.05 | 27.85 | 29.03 | 29.17 | 29.01 |
| 24,505 B | **31.62** | **31.14** | **30.94** | **31.77** | **31.97** | **32.08** |

---

## 4. Information-Theoretic Analysis & Validated Distortion Audit

![rANS95 Entropy Cascade](figures/rans95_cascade.png)

- **`r6_studio.py`**: zero-order empirical entropy **`H(S) = 4.886 b/w`** vs. **`4.902 b/w`** physical stream rate (`+0.016 b/w`, **0.33%** overhead; ideal cross-entropy `4.891 b/w`).
- **`r6_subpng.py`**: **`H(S) = 4.996 b/w`** vs. **`5.013 b/w`** (`+0.017 b/w`, **0.34%** overhead; ideal cross-entropy `5.003 b/w`).
- **Printable-ASCII tax**: `log2(95) = 6.570` vs. `8.000` bits/byte → **`17.9%` capacity loss** (**`21.8%` storage expansion** over ideal binary); `23,271 B` of ASCII weights hold `19,111 B` of information.
- **Heuristic surface budget** *(not a proven lower bound)*: `~12k–18k` visible surface elements roughly correspond to `~6–13 KB` binary (`~9–17 KB` ASCII), putting `r6_studio.py` roughly `1.9×–4.1×` above that conjecture.

### Validated Round 7 Diagnostics (`diag_fisher.py` + `diag_r7_validate.py`)

First measured a squared mini-batch gradient proxy (`240` single-view `512`-ray batches; *not* per-ray Fisher or exact Hessian), then validated directly via `±Δ/2` uniform noise injection (`10 MC × 48×512` train rays) and random-probe Gauss–Newton curvature (`240×512` rays, split-half `r = 0.954–0.957`):

| Model | Direct `±Δ/2` `ΔMSE` max/min | GN `H̄Δ²` max/min | `G_layer` (`ΔMSE` / `GN`) | Halfway `K` | Total GN vs. deployed | SVD eff. rank |
|---|---:|---:|---|---|---:|---|
| **`r6_subpng.py`** | **`2.53×`** (`L0` vs `L2`) | **`3.03×`** | `0.067` / `0.084 b/w` | `58 / 47 / 44` | `0.133 b/w` | `39.2–40.4 / 50` |
| **`r6_studio.py`** | **`7.16×`** (`L0` vs `L2`) | **`6.28×`** | **`0.237` / `0.231 b/w`** | **`67 / 46 / 42 / 44`** | **`0.312 b/w`** | `64.5–67.3 / 85` |

- Under the gradient proxy, Studio's split-half `Cov(ln F₁, ln F₂) = 0.507` is **`52.7%` within-layer** (mean `0.267`; Sub-PNG is mostly between-layer: `0.213 / 0.599`).
- Hidden matrices are nearly full-rank under SVD (`76%–81%` effective rank; `89%–92%` energy at `H/2`). Adjacent signed-symbol correlations are near zero (`−0.010` to `+0.002`), per-layer conditional entropy drops only `0.010–0.011 b/w`, and zeros are only `4.95%–5.87%`.

### Empirical Entropy-Push Ablations (Rounds 7–8)

Controlled `88/12` validation on `data/train_data.npz` (Studio baseline `P0`: `H=85, L=4`, **`30.892 dB`**, `24,898 B`, `4.976 b/w`):

- **Round 7 (allocation & geometry):** Halfway per-layer `k_layers = 67/45/41/43` gained `+0.018 dB` (`-18 B` payload) but added `+106 B` multi-table decoder code (`+88 B` net). Splitting view direction from SDF (`-0.058 dB`, `+19 B`, `+373 ms/fr`) and coding the flatter 95-level `B` block with shared hidden `τ` (`+48 B`) both regressed.
- **Round 8 (coding, rounding, RD-QAT, & pruning):** Using literal `\n` as a 96th legal ASCII symbol (`(r_[*...]-32)%117`, `+6 B`) saves `~35 B` net for free. Post-hoc GN-aware rounding (`EC-Round`) barely moves entropy (`-63 B` at `-0.189 dB`), while bounded-scale generalized-Gaussian RD-QAT reached `4.46 b/w` (`-2,289 B`, `-0.380 dB`). **Global GN pruning (`H_gn · w²`) with a parametric notched-Gaussian spike-and-slab PMF** (`exp(-.5*(u/t)**2)*(1-exp(-(u/g)**2))` plus `F[24]+=b`, zero `abs(`, cutting KL `16–18×` to `0.005 b/w`) broke the `4.89 b/w` wall cleanly: `25%` pruning hit **`4.549 b/w`** (`23,022 B`, `-1,876 B`, `-0.049 dB`, `0.026 dB/KB`) and `40%` hit **`4.008 b/w`** (`20,654 B`, `-4,244 B`, `-0.489 dB`).
- **Reinvestment test:** Trading `28%` sparsity for wider matrices broke roughly even—Studio `H=90` (`30.905 dB`, `25,027 B`) and Sub-PNG `H=53` (`28.139 dB`, `7,995 B` vs. dense `H=50`: `28.166 dB`, `7,831 B`)—and HashedNet `L=4` (`-0.03 dB` matched) did not beat `L=3`, confirming Round 6's dense champions sit tightly on the Pareto frontier.

---

## 5. Speculative Future Work: Full 3D Scenes

Outside our current pure coordinate-MLP benchmark: forward-facing scenes (LLFF) via NDC warping + disparity sampling (`~40–60 B` extra code, `~35–100 KB` conjectured); unbounded 360° scenes via Mip-NeRF 360 contraction, a `1–2 KB` NeuS proposal MLP, and compressed 2D triplanes/TensoRF (departing from pure MLPs).

---

## Appendix: Verbatim 619-Byte Zero-Symmetry Champion (`submissions/r3_nosym_20db.py`)

```python
from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"~jI#J#+j_3~Kra<Z[=jm\IG_#:X=]Z?`rgFIa(4G7]OGMn~@?`D4DYN]9]ZSk>jnOPYDBTPQXVUQOBPIKZb<YTdNTPX_DDKWe;D<<8eS9/VSYbn^Ye9K;TZb<aI<CZWG^@UVQflP?gP^pTIS9B}w#-D>CR,]XFS*4KI:;YbJV$S?=GYIg6Wc)SPPNC]AR1@FAVBN_IZSd<\I_ujsS7Gd?K6<FV]h:m4KK@3KBIVFK,^yEcc8`UV_BKTh_ZUNG:WhmFF<CA[FCOi<>1^Ds\XRAeXMb:<n5L"].reshape(22,13)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.035,-.042,.13])
```
