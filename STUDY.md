# Study Notes — Single-Image Dehazing

Plain-English notes to study after the code is done. Each section is filled in when the
matching code is written, so the notes always describe the code that actually exists.

Contents
1. The haze model I = J·t + A(1−t)
2. Histogram equalization and CLAHE — _Phase 1, step 3_
3. Dark Channel Prior, step by step — _Phase 1, step 3_
4. The guided filter — _Phase 1, step 3_
5. Why DCP fails on sky and white regions — _Phase 1, step 3_
6. DehazeFormer and how it differs from the priors — _Phase 1, step 4_
7. Metrics: PSNR, SSIM, CIEDE2000, runtime — _Phase 1, step 2_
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

_Sections 2–10 are added together with the corresponding code._
