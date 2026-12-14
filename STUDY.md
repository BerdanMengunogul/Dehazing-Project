# Study Notes — Single-Image Dehazing

Plain-English notes to study after the code is done. Each section is filled in when the
matching code is written, so the notes always describe the code that actually exists.

Contents
1. The haze model I = J·t + A(1−t)
2. Histogram equalization and CLAHE
3. Dark Channel Prior, step by step
4. The guided filter
5. Why DCP fails on sky and white regions
6. DehazeFormer and how it differs from the priors
7. Metrics: PSNR, SSIM, CIEDE2000, runtime
8. Color Attenuation Prior
9. No-reference metrics: NIQE, BRISQUE, FADE — _Phase 2_
10. Likely professor questions (15) with short answers

---

## 1. The haze model

Almost every dehazing method, classical or learned, starts from the **atmospheric scattering
model** (Koschmieder's law, in the form popularised by McCartney's *Optics of the Atmosphere*, 1976,
and used by He et al. 2009/2011):

$$ I(x) = J(x)\,t(x) + A\,\bigl(1 - t(x)\bigr) $$

| Symbol | Meaning | Known? |
|---|---|---|
| `x` | a pixel position | — |
| `I(x)` | the **observed hazy** image (what the camera recorded) | yes, the input |
| `J(x)` | the **scene radiance**: the haze-free image we want | **no**, this is the goal |
| `A` | the **atmospheric light**: colour/brightness of the haze itself (roughly the colour of the sky / fog), one RGB value for the whole image | no |
| `t(x)` | the **transmission**: fraction of the light from the object that reaches the camera without being scattered, between 0 and 1 | no |

**Reading the equation in words.** Each pixel is a mix of two things:
- `J·t` — the *direct attenuation*: the true object colour, dimmed because part of its light
  got scattered away on the way to the camera.
- `A·(1−t)` — the *airlight*: light from the environment scattered *into* the line of sight;
  it adds a whitish/greyish veil.

When `t = 1` (no haze) we see `J` exactly. When `t = 0` (infinitely thick haze) we see only `A`.
In between, the pixel is a linear blend of the true colour and the haze colour, with `t` as
the mixing weight.

**Transmission and depth.** For homogeneous haze,

$$ t(x) = e^{-\beta\, d(x)} $$

where `d(x)` is the distance from the camera to the scene point and `β` is the scattering
coefficient (thicker haze → larger β). So far-away objects have small `t` and look more washed
out. This is exactly how SOTS was synthesised: clear indoor NYU images + their depth maps,
with different `A` and `β` values → 10 hazy versions per scene.

**Why the problem is hard (ill-posed).** For a colour image, each pixel gives 3 equations
(R, G, B) but has 3 unknowns in `J`, plus 1 unknown `t`, and `A` adds 3 more for the image.
There are more unknowns than equations, so there are infinitely many (J, t, A) that explain the
same I. Every method needs **extra knowledge**:
- *Priors* (DCP, CAP): hand-designed statistical rules about what haze-free images look like.
- *Learning* (DehazeFormer): the "rule" is learned from many (hazy, clear) training pairs.

**Recovering J once t and A are known.** Rearranging the model:

$$ J(x) = \frac{I(x) - A}{\max\bigl(t(x),\, t_0\bigr)} + A $$

The lower bound `t0` (typically 0.1) prevents dividing by values near zero, which would blow up
noise in very hazy regions.

**Note:** HE and CLAHE do *not* use this model at all; they only stretch contrast. That is why
they are included as baselines: they show how much a physical model adds.

---

## 2. Histogram equalization and CLAHE

Code: `src/histeq.py`, `src/clahe.py` (own code). Both are **contrast enhancement**, not
dehazing: they never estimate `t` or `A`. They are baselines that answer "how far do you get
by just stretching contrast?"

**Why haze looks like low contrast.** From the haze model, `I = J·t + A(1−t)`: every pixel is
pulled towards `A` by the same factor. Dark pixels get lifted, so the histogram is squeezed
into a narrow, bright band. Stretching that band back out is the idea behind HE.

**Luminance only.** Both methods work on `Y` of YCbCr (BT.601: `Y = 0.299R + 0.587G + 0.114B`)
and keep the colour channels `Cb`, `Cr`. Equalizing R, G, B separately would give each channel
its own curve and change the colours (a grey pixel would stop being grey). After changing
`Y`, the image is converted back to RGB and clipped to [0, 1].

**Global HE.** With `h(k)` the number of pixels at grey level `k` (256 levels):

$$ \mathrm{cdf}(k) = \sum_{j\le k} h(j), \qquad T(k) = \mathrm{round}\Bigl(\frac{\mathrm{cdf}(k) - \mathrm{cdf}_{\min}}{N - \mathrm{cdf}_{\min}}\,(L-1)\Bigr) $$

- Why it flattens the histogram: applying a variable's own CDF to it gives a uniformly
  distributed result. Frequent levels are spread far apart and rare levels are squeezed together.
- The curve's slope at level `k` is proportional to `h(k)`. Big peaks get stretched a lot, and
  that is also where noise is amplified.
- Weakness: one curve for the whole image. A large bright region (a white wall) dominates the
  histogram and decides the curve for everything else.

**CLAHE (Zuiderveld 1994).** It fixes HE's two weaknesses:
1. *Adaptive*: the image is split into an 8×8 grid of tiles, and each tile gets its own HE curve.
2. *Contrast limited*: before the CDF, each tile's histogram is clipped at
   `clip_limit × (pixels per tile) / 256` (`clip_limit = 2.0`: twice the height of a flat histogram).
   The clipped counts are spread evenly over all levels. Since the slope of the curve equals the
   histogram height, this caps the contrast gain, so flat regions do not turn into amplified noise.
3. *Bilinear interpolation*: a pixel is mapped by the curves of the 4 nearest tile centres and the
   results are blended by distance. Without this, tile borders would show as visible blocks.

**Implementation checks** (`src/verify_classical.py`): HE gives exactly the same 8-bit output
as OpenCV's `equalizeHist`. CLAHE differs from OpenCV's `createCLAHE` by at most 1 grey level, on
0.035 % of pixels (float rounding in the interpolation). OpenCV is used only for this check.

**Results on SOTS-indoor** (500 images): HE 15.08 dB / SSIM 0.757 / ΔE₀₀ 13.79; CLAHE 12.98 dB /
0.721 / 17.78 (hazy input: 11.97 / 0.695 / 20.32). Both run in tens of ms on the CPU.
- HE does better than CLAHE here. The haze is a global veil, and one global stretch removes much
  of it: the darkest pixels are pushed back to black.
- CLAHE boosts *local* detail, but each tile is stretched only up to the clip limit, so the
  overall veil (the low global contrast) mostly stays. It looks sharper but is still hazy.
- Neither restores colour saturation (Cb and Cr are unchanged), and neither knows *where* the
  haze is thick. DCP does both.

## 3. Dark Channel Prior, step by step

Code: `src/dcp.py` (own code). Paper: He, Sun, Tang, CVPR 2009 / TPAMI 2011.

**The prior (an observation about clear images).** In most patches of haze-free outdoor images
that are not sky, *at least one colour channel has some pixels that are very dark*: shadows,
colourful objects (a red object has little green and blue), dark objects. So the **dark channel**

$$ J^{\text{dark}}(x) = \min_{y\in\Omega(x)}\ \min_{c\in\{R,G,B\}} J^c(y) \approx 0 $$

(`Ω(x)` = 15×15 patch around x). Haze adds `A(1−t)` to every pixel, which lifts exactly those
dark pixels. So in a *hazy* image the dark channel is bright where the haze is thick: it is a
rough haze-thickness map.

**Step 1: dark channel** (`dark_channel`). Per-pixel minimum over R, G, B, then a 15×15 minimum
filter. The minimum over a square is separable (rows, then columns), so it costs 2×15
comparisons per pixel instead of 225.

**Step 2: atmospheric light A** (`atmospheric_light`). Take the 0.1 % pixels with the brightest
dark channel (the most haze-opaque ones, where `I ≈ A` because `t ≈ 0`). Among those, take the
one with the highest intensity in `I`, and its colour is `A`. Taking simply the brightest pixel of
the image would often hit a lamp or a white object instead of the haze.

**Step 3: coarse transmission** (`transmission`). Divide the haze model by `A` and take the dark
channel of both sides, assuming `t` is constant within a patch:

$$ \min\min \frac{I}{A} = t\cdot\underbrace{\min\min\frac{J}{A}}_{\approx\,0\ \text{(prior)}} + (1-t) \;\Rightarrow\; \tilde t(x) = 1 - \omega\,\min_{y\in\Omega(x)}\min_c \frac{I^c(y)}{A^c} $$

`ω = 0.95` deliberately leaves 5 % of the haze. Without any haze, distant things look unnaturally
flat, and it also guards against over-correcting. `t̃` is constant-ish per 15×15 patch, so it
has **blocks and halos** at depth edges (see the coarse `t` in the figures).

**Step 4: refine t with the guided filter** (`refine_transmission`, section 4). The guide is the
hazy RGB image, with `r = 60` and `ε = 10⁻⁴`. The paper used soft matting here, which is much slower.

**Step 5: recover J** (`recover`):

$$ J(x) = \frac{I(x) - A}{\max(t(x),\,t_0)} + A, \qquad t_0 = 0.1 $$

`t0` caps the amplification at 10×. Where `t → 0`, `I − A` is mostly noise.

**Parameters** are the papers' values (15×15, ω = 0.95, t0 = 0.1, top 0.1 %, r = 60,
ε = 10⁻⁴). They were fixed in advance and **not tuned on SOTS**: tuning on the test set would
make the comparison unfair. Sensitivity to them is Phase 2, step 9.

**Results on SOTS-indoor:** DCP 19.80 dB / SSIM 0.853 / ΔE₀₀ 7.48, ~330–450 ms per image (CPU;
the mean varies with machine load, see README §6).
Without the refinement (step 4 skipped): 17.94 dB / 0.789 / 8.52, 57 ms. So the guided filter is
worth +1.9 dB and +0.06 SSIM, because it removes the halos.

**Where the time goes** (one 620×460 image, i7-12700H): dark channel ~18 ms, A ~1 ms, transmission
~22 ms, guided filter (colour guide) ~274 ms, recovery ~14 ms. The colour guided filter needs ~20
box filters plus a 3×3 matrix inverse per pixel. A grey guide would take ~80 ms (but sees no
edges between colours of equal brightness).

## 4. The guided filter

Code: `src/guided_filter.py` (own code). Paper: He, Sun, Tang, ECCV 2010 / TPAMI 2013.

**What it is for.** Smooth an input `p` (here the blocky `t̃`) while making it follow the edges of
a *guidance* image `I` (here the hazy image). It is an edge-preserving filter like the bilateral
filter, but it costs O(N) whatever the radius, and it does not produce gradient-reversal artefacts.

**Local linear model.** In every window `w_k` (radius r) the output is a linear function of the guide:

$$ q_i = a_k I_i + b_k \quad (i \in w_k) $$

So `∇q = a ∇I`: q can only have an edge where I has one. `a_k, b_k` minimise
`Σ (a_k I_i + b_k − p_i)² + ε a_k²` (least squares with a penalty on `a`). The solution:

$$ a_k = \frac{\mathrm{cov}_k(I,p)}{\mathrm{var}_k(I) + \varepsilon}, \qquad b_k = \bar p_k - a_k \bar I_k $$

- **Edge** in the window (`var(I) ≫ ε`): `a ≈ cov/var`, and q follows the guide's structure.
- **Flat** window (`var(I) ≪ ε`): `a ≈ 0`, `b ≈ mean(p)`, so q is just p averaged.
- So **ε decides what counts as an edge** (in intensity², e.g. ε = 10⁻⁴ ↔ std 0.01) and
  **r** is the smoothing scale.

Every pixel lies in (2r+1)² windows, each with its own (a, b), so the output averages them:
`q_i = mean(a)_i · I_i + mean(b)_i`.

**Colour guide.** `a_k` becomes a 3-vector: `a_k = (Σ_k + εU)⁻¹ cov_k(I, p)`, with `Σ_k` the 3×3
colour covariance in the window. This catches edges between regions of equal brightness but
different colour. The 3×3 inverse is written out with cofactors and vectorised over all pixels.

**Why O(N): the box filter.** Every quantity above is a window mean. With a cumulative sum
`S(j) = x(0)+…+x(j−1)`, the sum over `[lo, hi)` is `S(hi) − S(lo)`, two look-ups whatever the
width. 2-D sums are done rows first, then columns. At the borders the window is cut to the image
and divided by the real pixel count (as in the authors' MATLAB code).

**Checks** (`src/verify_classical.py`): grey and colour versions match a brute-force
implementation (explicit least squares in every window) to ~10⁻¹⁵; the box filter matches a
brute-force mean and OpenCV's `boxFilter` (interior); a constant input stays constant; with
guide = input and ε → 0 the filter is the identity.

## 5. Why DCP fails on sky and white regions

The prior assumes every patch contains a dark pixel in some channel. **Bright, colourless
regions break it:** sky, white walls, white tables, paper, light sources. There `min_c J^c` is
large even without haze, so:

1. The dark channel is high, and DCP reads that as thick haze.
2. `t̃ = 1 − ω·dark(I/A)` comes out far too small, often near `t0`.
3. Recovery divides `I − A` by that small t. Since `I` is close to `A`, the result is pushed
   towards black or towards a strong colour cast, and noise and compression artefacts are
   amplified ×10.

**In SOTS-indoor** there is no sky, but there are white walls, ceilings and tables. The clearest
case is **scene 1416** (a large white dining table, a white wall on the right). Its ground-truth
dark channel has a mean of 0.40, the highest of all 50 scenes (median 0.19, lowest 0.06): the
prior is plainly false there. DCP's transmission on the table drops to ~0.2, and the table comes
out dark and purple-grey; the wall gets a blue cast. Scene 1416 has the 10 worst DCP scores of
all 500 images (~11.0 dB, *below* the hazy input). Figure: `results/figures/dcp_failure_1416_1.png`
(GT dark channel, hazy dark channel, transmission) and the last row of `compare_all.png`.

**Second effect, on A:** the brightest dark-channel pixels can be on a white object instead of in
the haze. On SOTS the estimated A is nearly pure white (≈ [1, 1, 1]) on every image we looked
at. If a white surface is picked instead of the haze, A is wrong for the whole image.

**Fixes in the literature** (not implemented here): treat bright regions separately (e.g.
segment the sky and give it a fixed t), raise t0, or use another prior. The Color Attenuation
Prior (Phase 2) uses brightness − saturation instead of the dark channel, and learned methods
such as DehazeFormer avoid hand-made assumptions altogether.

---

## 6. DehazeFormer and how it differs from the priors

Paper: Song et al., IEEE TIP 2023. Code: `third_party/DehazeFormer` (official, unmodified).
Model definition: `models/dehazeformer.py`. Weights: the authors' "indoor" models, trained on
RESIDE ITS (indoor training set), so SOTS-indoor is in-distribution for them.

**The idea in one sentence.** Instead of a hand-made rule (dark channel, colour attenuation),
a network learns the mapping hazy → clear from many training pairs.

**Architecture (what the code does).**
- A **U-Net shape** with 5 stages: full resolution → ½ → ¼ → ½ → full. Downsampling with
  strided convolutions (`PatchEmbed`), upsampling with `PatchUnEmbed` (pixel shuffle), and
  skip connections from encoder to decoder so fine detail is not lost.
- Each stage is a stack of **Transformer blocks** in the style of the Swin Transformer:
  self-attention inside **8×8 windows** (attention over the whole image would cost
  O((HW)²)), with every other block shifting the windows so information crosses window borders.
- Changes the authors made for dehazing (all visible in the code):
  - **RLN (rescaled layer normalisation)**: normal LayerNorm removes each feature's mean and
    std, but in dehazing those statistics *carry* information (haze changes brightness and
    contrast). RLN normalises, then multiplies/adds back values learned from the removed std/mean.
  - **ReLU instead of GELU** in the MLP.
  - **Spatial information aggregation**: a 5×5 depthwise convolution in parallel with the
    window attention, so the block sees local neighbourhoods across window borders. In
    DehazeFormer-B, only the *last* ¼, ½ and ¾ of the blocks in stages 1–3 use attention
    (`attn_ratio`); the others, and all of stages 4–5, are convolution only.
  - **SK fusion** instead of plain concatenation at the skip connections: a small channel
    attention learns how much to take from the skip and how much from the upsampled path.
- **Soft reconstruction** (end of `forward`): the network does not output the clear image
  directly. It outputs a 1-channel map K and a 3-channel map B and returns
  $$ J = K \odot I - B + I $$
  Compare with the haze model solved for J: J = I/t − A/t + A. Setting K = 1/t − 1 and
  B = A(1/t − 1) gives exactly that form. So the output layer is shaped like the physics,
  but K and B are free per pixel and learned, not derived from a prior.

**T / S / B variants**: same widths (24, 48, 96, 48, 24 channels) and design, only the
number of blocks per stage grows: T (4, 4, 4, 2, 2), S (8, 8, 8, 4, 4), B (16, 16, 16, 8, 8)
(`dehazeformer_t/s/b()` in the model file; T also uses no attention in stage 1). That is why
the runtime roughly doubles from T to S to B (95 → 206 → 425 ms). Paper
#Param / MACs at 256×256: T 0.69 M / 6.7 G, S 1.28 M / 13.1 G, B 2.51 M / 25.8 G
(*to be confirmed against the paper*).

**Our results on SOTS-indoor** (see README §6): B 37.81 dB / SSIM 0.991 / ΔE₀₀ 0.89, i.e.
+26 dB over the hazy input. The official `test.py` reproduces the paper's 37.84 dB exactly.

**Why it is slow on our GPU (425 ms per 620×460 image for B).** Stages 1 and 5 run at full
resolution (patch size 1): 24 blocks on 620×460 positions. The PyTorch profiler showed that
about half of the GPU time goes to memory-bound operations (reshaping into windows, padding,
normalisation, element-wise maths), not to matrix multiplications, and a laptop GPU has limited
memory bandwidth. MACs alone therefore underestimate the runtime. The paper does not report a
runtime, so there is nothing to compare against.

**How it differs from the priors (DCP, CAP).**

| | Priors (DCP, CAP) | DehazeFormer |
|---|---|---|
| Knowledge comes from | a hand-designed statistical rule | ~14k training pairs (ITS) |
| Estimates | t and A explicitly, then inverts the haze model | K and B implicitly, end to end |
| Training data needed | none | yes, paired hazy/clear images |
| Fails when | the rule does not hold (DCP: sky/white objects) | the input looks unlike the training data (e.g. real haze vs. synthetic) |
| Runtime | CPU, no GPU needed | GPU, millions of parameters |
| Interpretability | every step can be explained | largely a black box |

Key caveat for the comparison: SOTS is synthesised with the *same* haze model and the *same*
kind of indoor scenes as ITS, so SOTS strongly favours a network trained on ITS. RTTS (real
haze, Phase 2) is the fairer test of generalisation.

## 7. Metrics: PSNR, SSIM, CIEDE2000, runtime

Code: `src/evaluate.py`. SOTS is synthetic, so every hazy image has its true haze-free
image (GT). That allows **full-reference** metrics: compare the output to the GT. (For real
haze, RTTS in Phase 2, there is no GT, so only no-reference metrics are possible.)

All images are handled as RGB floats in [0, 1] (`src/io_utils.py`).

**PSNR (peak signal-to-noise ratio), dB, higher = better.**

$$ \mathrm{MSE} = \frac{1}{3HW}\sum (J_{\text{out}} - J_{\text{GT}})^2, \qquad \mathrm{PSNR} = 10\log_{10}\frac{1}{\mathrm{MSE}} $$

- Pure pixel error on a log scale. Halving the MSE adds ~3 dB.
- Weakness: it treats every pixel error the same, so a small overall brightness shift can
  cost more dB than a visibly ugly artefact in a small region.
- Same definition as DehazeFormer's `test.py` (RGB, range 1), so our numbers are comparable
  with the paper.

**SSIM (structural similarity, Wang et al. 2004), in [−1, 1], higher = better.**

Compares local windows of the two images on three things: mean brightness (luminance),
standard deviation (contrast) and correlation (structure):

$$ \mathrm{SSIM}(x,y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)} $$

- Computed in an 11×11 Gaussian window (σ = 1.5) that slides over the image; the map is
  averaged, per RGB channel, then over the channels. These are the settings of the original paper.
- Closer to perception than PSNR: haze mostly destroys contrast and structure, which is
  exactly what SSIM measures.
- `C1`, `C2` are small constants that avoid dividing by ~0 in flat regions.
- Library: scikit-image `structural_similarity` (cited, not own code).
- **Difference from DehazeFormer's script**: their `test.py` first downsamples both images to
  a short side of ~256 px (a recommendation by Zhou Wang). We compute SSIM at full
  resolution for *every* method, so our DehazeFormer SSIM can differ slightly from the paper,
  but all methods in our table are scored the same way.

**CIEDE2000 (ΔE₀₀, Sharma et al. 2005), lower = better.**

- Converts both images to CIELAB, a colour space where distances roughly match perceived
  colour differences, then computes ΔE₀₀ per pixel and averages.
- ΔE₀₀ refines the plain Lab distance with corrections for lightness, chroma and hue.
  Rough scale: ~1 is just noticeable, > 5 is clearly a different colour.
- Why it is here: PSNR/SSIM do not single out **colour casts**, and dehazing methods
  often shift colours (DCP's estimate of the atmospheric light A is a typical cause).
- Library: scikit-image `rgb2lab` + `deltaE_ciede2000`.

**Runtime (ms per image).** Measured by the script that runs each method, around the method
call only (no file I/O, no metric computation), and saved as `runtime.csv` next to the outputs.
`evaluate.py` only averages it. Classical methods run on the CPU, DehazeFormer on the GPU, so
the hardware is stated with the table.

**How the evaluation was checked.**
- An image compared with itself gives PSNR = ∞, SSIM = 1, ΔE₀₀ = 0.
- PSNR equals scikit-image's `peak_signal_noise_ratio`; SSIM matches the independent
  `pytorch_msssim` implementation to 4 decimals; ΔE₀₀ reproduces test pair 1 from Sharma et al.'s
  published table (2.0425).
- Parallel and single-process runs give identical per-image CSVs.

**Baseline: the hazy input itself** scores PSNR 11.97 dB, SSIM 0.695, ΔE₀₀ 20.32 on the 500
SOTS-indoor images. Any dehazing method has to beat this to be doing something useful.

---

## 8. Color Attenuation Prior

Code: `src/cap.py` (own code). Paper: Zhu, Mai, Shao, *A Fast Single Image Haze Removal
Algorithm Using Color Attenuation Prior*, IEEE TIP 2015, DOI 10.1109/TIP.2015.2446191. All
values below were read from the paper's text.

**The prior (an observation about hazy images).** Haze does two things to a pixel: the airlight
`A(1−t)` makes it **brighter**, and mixing with the near-white `A` makes it **less saturated**
(greyer). Close, clear objects: brightness and saturation are about equal. Far, hazy objects:
high brightness, low saturation. So `brightness − saturation` grows with haze density, and haze
density grows with depth.

**The model (paper eq. 8).** Depth as a linear function of HSV value `v = max(R,G,B)` and
saturation `s = (max − min)/max`:

$$ d(x) = \theta_0 + \theta_1 v(x) + \theta_2 s(x) + \varepsilon(x), \qquad \varepsilon \sim \mathcal N(0, \sigma^2) $$

with **θ₀ = 0.121779, θ₁ = 0.959710, θ₂ = −0.780245** (σ = 0.041337). The coefficients are
**learned**, not hand-set: the authors made 500 synthetic hazy images (haze-free images + random
depth maps, 120 million pixels) and fitted θ by maximum likelihood (gradient ascent). So CAP
sits between DCP (pure hand-made rule) and DehazeFormer (millions of learned weights): a
hand-chosen *form* (linear in v and s) with 3 learned numbers.

**Pipeline** (one function each in `cap.py`):
1. `v`, `s` from HSV.
2. Raw depth `d = θ₀ + θ₁v + θ₂s`.
3. **Minimum filter**, 15×15 (paper eq. 21, r = 15). White objects are bright and unsaturated, so
   step 2 puts them far away, like haze. Assuming depth is locally constant, the minimum over
   the neighbourhood picks a darker or more colourful pixel next to the white object.
4. **Guided filter** to remove the blocks from step 3 (guide = hazy RGB image). The paper uses
   the guided filter but gives no radius or ε, so we use DCP's (r = 60, ε = 10⁻⁴): both priors
   get the identical refinement, and the comparison isolates the prior itself.
5. **Atmospheric light**: top 0.1 % deepest pixels, brightest of those in `I` (DCP's rule with
   the depth map in place of the dark channel).
6. **Recovery** (paper eq. 23): `t = e^{−βd}` with β = 1.0, and
   $$ J = \frac{I - A}{\min(\max(t, 0.1),\, 0.9)} + A $$
   The upper limit 0.9 always removes a little haze; the lower limit 0.1 caps amplification (DCP's t₀).

**Difference from DCP, in one line.** DCP measures haze thickness with the darkest channel in
a patch (needs a dark pixel); CAP with brightness minus saturation (needs colour). Both then
invert the same haze model.

**Results on SOTS-indoor (500 images):** CAP 21.17 dB / SSIM 0.860 / ΔE₀₀ 6.23, better than DCP
(19.80 / 0.853 / 7.48) on all three. Without the guided filter: 20.35 / 0.834 / 6.95, so the
refinement adds +0.8 dB (DCP: +1.9 dB). Runtime about the same as DCP: the guided filter dominates both.

**Where CAP beats DCP, and where not** (per-image PSNR):
- CAP is better on 347/500 images (+1.37 dB on average). It falls below the hazy input on only
  4 images (DCP: 23).
- **White surfaces: CAP fixes DCP's failure case.** Scene 1416 (white table and wall): CAP
  17.5 dB vs. DCP 11.1 dB (+6.4 dB). The 15×15 minimum takes the depth from coloured
  neighbours, while DCP's dark channel stays high on the whole white area.
- **Dense haze: DCP is better.** Split the images by the hazy input's PSNR into quarters: in the
  densest quarter DCP 20.3 dB vs. CAP 18.4 dB; in the three lighter quarters CAP leads by
  1.4–3.3 dB.
- **Why CAP under-corrects dense haze** (follows from the numbers): depth is largest for a white
  pixel (v = 1, s = 0), `d = θ₀ + θ₁ ≈ 1.08`, so with β = 1, `t ≥ e^{−1.08} ≈ 0.34`. CAP never
  amplifies by more than ~3×, while DCP can reach 10× (t₀ = 0.1). For thick haze, CAP's t is too
  high, so haze is left in. A larger β would help dense haze but over-correct light haze: β is
  one global constant, and the paper sets it to 1.0 for all images.

_Section 9 is added with the RTTS code._

---

## 10. Likely professor questions (15) with short answers

Numbers are from our own runs on the 500 SOTS-indoor images (README results table).

**1. What is the haze model, and why can't you just invert it?**
`I = J·t + A(1−t)`. Per pixel there are 3 equations (R, G, B) but 4 unknowns (3 for `J`, 1 for `t`), plus `A` for
the whole image. That is under-determined, so every method adds knowledge: a prior (DCP) or training data (DehazeFormer). §1.

**2. Why are HE and CLAHE in the comparison if they are not dehazing methods?**
They are baselines. They only stretch contrast and never estimate `t` or `A`, so the gap to DCP shows what the physical
model adds: HE 15.08 dB vs. DCP 19.80 dB. §2.

**3. Why is HE better than CLAHE here, when CLAHE is usually called the better method?**
SOTS haze is a global veil, and one global curve removes much of it (darkest pixels go back to black). CLAHE limits
contrast per tile, so it sharpens local detail but leaves the global veil. 15.08 vs. 12.98 dB. §2.

**4. State the dark channel prior in one sentence.**
In haze-free, non-sky outdoor patches, at least one colour channel has some near-zero pixels, so the dark channel of
a clear image is ≈ 0; in a hazy image it is lifted by the airlight, which makes it a haze-thickness map. §3.

**5. How do you get the transmission from the dark channel?**
Divide the model by `A`, take the dark channel of both sides, assume `t` is constant in the patch and use dark(J) ≈ 0:
`t̃ = 1 − ω·dark(I/A)`. §3.

**6. What do ω = 0.95 and t₀ = 0.1 do?**
ω keeps 5 % of the haze so distant objects still look distant and over-correction is limited. t₀ caps the
amplification `1/t` at 10×, so noise in dense-haze regions is not blown up. §3.

**7. Why not take the brightest pixel as the atmospheric light?**
It is often a lamp or a white object, not haze. DCP first takes the 0.1 % most haze-opaque pixels (brightest dark
channel), then the brightest of those. §3.

**8. What does the guided filter add, and how much?**
It removes the blocks and halos of the patch-wise `t̃` by making `t` locally linear in the image colours, so `t`
follows object edges. +1.9 dB (17.94 → 19.80) and +0.06 SSIM, at about 60 → 350 ms (medians). §3–4.

**9. Why is the guided filter O(N) whatever the radius?**
All its terms are window means, and a window sum from cumulative sums costs two look-ups regardless of width. §4.

**10. Where and why does DCP fail?**
On bright, colourless surfaces (sky; in SOTS white tables and walls): their dark channel is high without haze, so
DCP sees thick haze, `t` is too low, and `(I−A)/t` darkens them and adds colour casts. Scene 1416: GT dark-channel mean
0.40 (median scene 0.19), ~11.0 dB, worse than the hazy input. §5.

**11. Did you tune the parameters on SOTS?**
No. All parameters are the papers' values, fixed before running. Tuning on the test set would bias the comparison.
Sensitivity to them is studied separately (Phase 2, step 9).

**12. Why is DehazeFormer 18 dB better than DCP?**
It was trained on ITS, which is made with the *same* haze model and the *same kind* of indoor scenes as SOTS, so SOTS is
in-distribution for it, while DCP's prior was observed on outdoor images and breaks on white indoor surfaces. That makes
SOTS a favourable test for it; real haze (RTTS) is the fairer test. §6.

**13. Is DehazeFormer's output layer related to the haze model?**
Yes: it outputs `J = K⊙I − B + I`. With `K = 1/t − 1`, `B = A(1/t − 1)` this is exactly the haze model solved for `J`,
but `K` and `B` are learned per pixel, not derived from a prior. §6.

**14. Why three metrics and not just PSNR?**
PSNR is plain pixel error and over-weights global brightness shifts; SSIM measures local contrast and structure, which
haze destroys; CIEDE2000 catches colour casts, a typical prior-based failure. §7.

**15. Are the runtimes comparable?**
Only roughly: classical methods run in NumPy on the CPU, DehazeFormer on the GPU; both are timed over the same span
(image in memory → image in memory, no file I/O, after warm-up). The table labels the device. §7.
