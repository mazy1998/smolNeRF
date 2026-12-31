# smolNeRF — Zero-Symmetry Printable-ASCII NeRFs: 619 B (20.85 dB) → 24.5 KB (31.59 dB)

Self-contained, printable-ASCII **Python + NumPy** programs encoding full 3D Neural Radiance Fields (NeRFs) on the Tiny-NeRF Lego benchmark (`100×100`) — **code, entropy decoder, ray generator, volumetric raymarcher, and learned weights all counted in the total `.py` file size**, with **zero external compression libraries** and **zero object-symmetry priors** (no `abs(x)` mirroring).

Inspired by [Miles Cranmer's 154-byte NumPy MNIST](https://x.com/MilesCranmer/status/2137236204248764563), [SolsticeEm73365's 130-byte canonicalized classifier](https://x.com/SolsticeEm73365/status/2137352725448818863), and [Yen-Jen Wang's 87-byte Jelly classifier](https://x.com/wangyenjen/status/2137519864122359994).

<p align="center">
  <img src="renders/smolnerf_preview.gif" alt="smolNeRF showcase reel: hero, code-to-weights morph, 8x loop activations, NeuS raymarch, GT curtain wipe, and true linear scale" width="520" />
  <br />
  <sub><em>Hero (24.5 KB · 31.59 dB) · 619 B code→weights morph · live 8× loop activations · NeuS slice raymarch · GT curtain wipe · true linear scale vs. Full &amp; Tiny NeRF</em></sub>
</p>

---

## Research Paper

- **Compiled PDF:** [paper/smolnerf_paper.pdf](paper/smolnerf_paper.pdf)
- **Markdown Edition:** [paper/smolnerf_paper.md](paper/smolnerf_paper.md)
- **LaTeX Source:** [paper/smolnerf_paper.tex](paper/smolnerf_paper.tex)
- **Figures:** [pareto_frontier.png](paper/figures/pareto_frontier.png) · [gt_comparison_grid.png](paper/figures/gt_comparison_grid.png) · [rans95_cascade.png](paper/figures/rans95_cascade.png)

---

## Flagship Showcase Videos (`1080×1080`, 30 fps H.264)

| Video | Description |
|---|---|
| [renders/smolnerf_editorial.mp4](renders/smolnerf_editorial.mp4) | **2-minute editorial film (`121 s`, 9 beats)** — code→weights morph, line-by-line walkthrough with live 13-tile `8×` loop activations, `619 B → 24.5 KB` bridge, Full vs. Tiny vs. smolNeRF row-by-row diff, live NeuS slice raymarch + crosshair, `400×400` GT curtain wipe + error map, `rANS95` entropy cascade, true linear scale |
| [renders/smolnerf_hq_showcase.mp4](renders/smolnerf_hq_showcase.mp4) | **4-tier zero-symmetry ladder (`619 B → 24.5 KB`)** — true linear scale, synchronized `2×2` dome fly-around, held-out comparisons |
| [renders/smolnerf_r6_997b_neus.mp4](renders/smolnerf_r6_997b_neus.mp4) | **997 B Sub-1 KB NeuS (`22.40 dB`)** |
| [renders/smolnerf_r6_2525b_hashed.mp4](renders/smolnerf_r6_2525b_hashed.mp4) | **HashedNet + NeuS (`24.28 dB`)** — same pixels now golfed to `2,375 B` in `r9_hash_2375b.py` (fits in 1 QR code) |
| [renders/smolnerf_r6_7875b_subpng.mp4](renders/smolnerf_r6_7875b_subpng.mp4) | **7,875 B Sub-PNG (`28.66 dB`, smaller than 1 test PNG)** |
| [renders/smolnerf_r6_24505b_studio.mp4](renders/smolnerf_r6_24505b_studio.mp4) | **24,505 B Studio (`31.59 dB`, smaller than 1 raw image)** |

![Pareto Frontier](renders/pareto_frontier.png)

---

## Official Zero-Symmetry Championship Ladder (`eval.py` Verified)

Reference sizes on locked held-out test views (`V100–V105`, elevations `7°–79°`):
- **Full ECCV 2020 NeRF** (coarse + fine, fp32 weights alone): `4,766,752 B`
- **Original `tiny_nerf`** (`8×256`, fp32 weights alone): `1,927,184 B`
- **1 raw `100×100×3` image**: `30,000 B`
- **1 mean test PNG**: `7,977 B`
- **1 standard QR code (Version 40-L binary)**: `2,953 B`

| Tier | Submission | Total B | Code / Weights | Mean PSNR | Min–Max | Render | vs. Full NeRF | vs. Tiny NeRF |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **≥ 20 dB** | [submissions/r3_nosym_20db.py](submissions/r3_nosym_20db.py) | **619 B** | 333 / 286 | **20.85 dB** | 19.64–23.51 | 224 ms/fr | **7,701×** | **3,113×** |
| **< 1 KB** | [submissions/r5_s1k_neus.py](submissions/r5_s1k_neus.py) | **997 B** | 367 / 630 | **22.40 dB** | 20.95–24.36 | 474 ms/fr | **4,781×** | **1,933×** |
| **1 QR Code** | [submissions/r9_hash_2375b.py](submissions/r9_hash_2375b.py) | **2,375 B** | 943 / 1,432 | **24.28 dB** | 23.18–25.93 | 916 ms/fr | **2,007×** | **811×** |
| **Sub-PNG** | [submissions/r6_subpng.py](submissions/r6_subpng.py) | **7,875 B** | 1,194 / 6,681 | **28.66 dB** | 27.85–29.17 | 1,288 ms/fr | **605×** | **245×** |
| **Studio (< 1 raw)** | [submissions/r6_studio.py](submissions/r6_studio.py) | **24,505 B** | 1,234 / 23,271 | **31.59 dB** | 30.94–32.08 | 2,683 ms/fr | **195×** | **79×** |

### Key Highlights
- **Zero symmetry (`0 abs(`)** across all five reigning champions — pure signed 3D coordinates `(x, y, z)`.
- **Near-Shannon-optimal portable `rANS95`**: `r6_studio.py` codes 28,900 hidden weights at **`4.902 Shannon bits/weight`** vs. exact empirical entropy **`4.886 bits/weight`** (**0.33% overhead**), using a tie-free single-float (`τ = 0.3`) Gaussian prior with zero `argsort` ambiguity and `38–46 ms` import/decode time.
- **Unconfounded `L=4` depth win**: at Studio scale, `H=84, L=4` beat `H=96, L=3` by `+0.148 dB` quantized (`+0.235 dB` fp32) on the `88/12` split.
- **Back-to-front loop golf (`--drop_mask`)**: eliminates scatter masking (`154–231 B` saved) with `< 4e-6` max pixel error vs. reference sweep.

---

## Scan a Full 3D NeRF (`2,375 B` Executable Python in One QR Code)

The entire self-contained [`submissions/r9_hash_2375b.py`](submissions/r9_hash_2375b.py) script—code, mixed-radix big-integer decoder, ray generator, NeuS raymarcher, and all learned weights—fits inside **one ISO/IEC 18004 Version 36-L QR code** (`161×161` modules, **`578 B` spare** under the Version 40-L binary limit of `2,953 B`).

<p align="center">
  <img src="assets/qr_r9_hash_2375b.png" alt="Scannable Version 36-L QR code containing the entire 2,375 B r9_hash_2375b.py 3D NeRF" width="380" />
  <br />
  <sub><em>QR Version 36-L (`161×161` modules · `6,962 B` PNG) → exact <strong>2,375 B</strong> executable Python + NumPy 3D NeRF (<strong>24.28 dB</strong>) · byte-for-byte verified with <code>zxing-cpp</code></em></sub>
</p>

---

## Strict Rules (`eval.py`)

- **Printable ASCII only**: bytes `32..126` + `\n`.
- **AST import audit**: **only `numpy`** allowed (no `zlib`, `bz2`, `lzma`, `base64`, `pickle`, `math`, `os`, `open`, `exec`, `eval`, or dunder attributes).
- **No test-set leakage**: training, QAT, architecture ablations (`88/12` split), and ASCII byte polishing run strictly on `data/train_data.npz` (views `0..99`). Views `100..105` are locked inside `eval.py`.
- **Interface**: `r(p, f)` takes `(4, 4)` camera-to-world pose `p` and float focal `f`, returning `(100, 100, 3)` finite float array in `< 10 s/frame`.

---

## Verbatim 619-Byte Zero-Symmetry Champion

[`submissions/r3_nosym_20db.py`](submissions/r3_nosym_20db.py) — **619 B total** (`333 B` code + `286 B` ASCII weights), **20.85 dB** mean PSNR:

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

---

## Reproduce & Verify

```bash
# Verify leaderboard & individual submissions
python eval.py --leaderboard

# Regenerate QR code, paper figures, and PDF
python experiments/make_qr.py
python paper/make_paper_figures.py
tectonic paper/smolnerf_paper.tex

# Regenerate Round 6 Pareto frontier & branded videos
python experiments/make_pareto.py
python experiments/make_editorial_v2.py --cache /tmp/smolnerf_cache
python experiments/make_hq_showcase.py
python experiments/make_all_videos.py --only r6_997b r6_2525b r6_7875b r6_24505b
```
