# Study Notes — Single-Image Dehazing

Plain-English notes to study after the code is done. Each section is filled in when the
matching code is written, so the notes always describe the code that actually exists.

Contents
1. The haze model I = J·t + A(1−t)
2. Histogram equalization and CLAHE — _Phase 1, step 3_
3. Dark Channel Prior, step by step — _Phase 1, step 3_
4. The guided filter — _Phase 1, step 3_
5. Why DCP fails on sky and white regions — _Phase 1, step 3_
6. DehazeFormer and how it differs from the priors
7. Metrics: PSNR, SSIM, CIEDE2000, runtime
8. Color Attenuation Prior — _Phase 2_
9. No-reference metrics: NIQE, BRISQUE, FADE — _Phase 2_
10. Likely professor questions (15) with short answers — _filled in at the end of Phase 1_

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

_Sections 2–6 and 8–10 are added together with the corresponding code._
