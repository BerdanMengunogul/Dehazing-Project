"""
cap.py — single-image dehazing with the Color Attenuation Prior (Zhu, Mai, Shao, "A Fast
Single Image Haze Removal Algorithm Using Color Attenuation Prior", IEEE Transactions on
Image Processing, 2015, DOI 10.1109/TIP.2015.2446191), written from scratch. Depth-map
refinement uses our own guided filter (guided_filter.py).

Haze model (STUDY.md section 1):   I(x) = J(x) t(x) + A (1 - t(x)),   t(x) = exp(-beta d(x))

The prior. Haze lifts the brightness of a pixel (airlight is added) and washes out its
colour (the pixel is mixed with the near-white A). So the denser the haze, the larger the
difference between brightness v and saturation s. Haze density grows with scene depth, so
the paper models depth as a linear function of v and s (its eq. 8):

    d(x) = theta0 + theta1 v(x) + theta2 s(x) + eps(x),     eps ~ N(0, sigma^2)

The coefficients were *learned* by the authors (maximum likelihood, gradient ascent) on 500
synthetic hazy images made from haze-free images with random depth maps (the paper quotes
120 million scene points). We use their published values; we do not re-learn them.

Pipeline (each step is one function below):
1. hsv_value_saturation(I)              v = max(R,G,B),  s = (max - min) / max
2. raw_depth(v, s)                      d = theta0 + theta1 v + theta2 s      (eq. 8)
3. min_filter(d, r)                     d_r = min over r x r of d             (eq. 21)
4. guided_filter(I, d_r)                refined depth (removes the blocks of step 3)
5. atmospheric_light(I, d)              brightest I among the 0.1 % deepest pixels
6. recover(I, A, d)                     J = (I - A) / min(max(exp(-beta d), 0.1), 0.9) + A   (eq. 23)

Parameters, as stated in the paper (Section IV-C and VI): theta0 = 0.121779,
theta1 = 0.959710, theta2 = -0.780245 (sigma = 0.041337 is only used for learning), r = 15,
beta = 1.0, top 0.1 % for A, t limited to [0.1, 0.9].
The paper says the guided filter is used but gives no radius or eps. We use the same values
as for DCP (r = 60, eps = 1e-4, colour guide), so both priors get the identical refinement
and the comparison isolates the prior itself. These were fixed in advance, not tuned on SOTS.
"""

from dataclasses import dataclass

import numpy as np

from dcp import min_filter
from guided_filter import guided_filter

# Learned coefficients of the linear depth model, from the paper (Section IV-C).
THETA0 = 0.121779
THETA1 = 0.959710
THETA2 = -0.780245


# --------------------------------------------------------------------------------------
# 1. Brightness and saturation
# --------------------------------------------------------------------------------------

def hsv_value_saturation(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The V and S channels of HSV, for an RGB image in [0, 1].

    v = max(R, G, B)                    brightness
    s = (max - min) / max               saturation: 0 for grey/white, 1 for a pure colour
    s is defined as 0 where max = 0 (black has no colour); np.divide with `where` avoids the
    0/0 warning there. Hue is not needed by the prior, so it is not computed.
    """
    mx = img.max(axis=2)
    mn = img.min(axis=2)
    s = np.divide(mx - mn, mx, out=np.zeros_like(mx), where=mx > 0)
    return mx, s


# --------------------------------------------------------------------------------------
# 2-4. Depth map
# --------------------------------------------------------------------------------------

def raw_depth(v: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Paper eq. 8 without the noise term: d = theta0 + theta1 v + theta2 s.

    theta1 > 0 and theta2 < 0: bright, colourless pixels (thick haze) get a large depth;
    dark or saturated pixels (clear, close objects) get a small one. The unit is the paper's
    "relative depth"; only exp(-beta d) is used, so the absolute scale goes into beta.
    """
    return THETA0 + THETA1 * v + THETA2 * s


@dataclass
class CAPResult:
    """Output image plus every intermediate, for figures and the demo."""
    J: np.ndarray            # dehazed image (H, W, 3)
    d_raw: np.ndarray        # depth from eq. 8, pixel by pixel (H, W)
    d_min: np.ndarray        # after the r x r minimum filter (H, W)
    d: np.ndarray            # depth used for recovery (H, W)
    A: np.ndarray            # atmospheric light (3,)
    t: np.ndarray            # transmission exp(-beta d), before the [0.1, 0.9] limit (H, W)


def refine_depth(img: np.ndarray, d_raw: np.ndarray, r: int = 15, refine: bool = True,
                 gf_radius: int = 60, gf_eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Steps 3 and 4. Returns (d_min, d).

    Step 3, minimum filter (paper eq. 21). White objects are bright and unsaturated, so eq. 8
    puts them far away, like haze. The paper assumes depth is locally constant and takes the
    minimum over an r x r neighbourhood: a white object almost always has darker or more
    colourful pixels next to it, at about the same depth, and those win the minimum.
    min_filter takes a radius, so r = 15 (odd) becomes radius 7: a 15 x 15 square.

    Step 4, guided filter. The minimum is constant over blocks, which would give blocky
    transmission and halos at depth edges; the guided filter (guide = hazy RGB image) makes
    the depth follow the image's edges, exactly as for DCP's transmission (STUDY.md §4).
    """
    if r % 2 == 0:
        raise ValueError("neighbourhood size r must be odd")
    d_min = min_filter(d_raw, r // 2)
    d = guided_filter(img, d_min, gf_radius, gf_eps) if refine else d_min
    return d_min, d


# --------------------------------------------------------------------------------------
# 5. Atmospheric light
# --------------------------------------------------------------------------------------

def atmospheric_light(img: np.ndarray, depth: np.ndarray, top: float = 0.001) -> np.ndarray:
    """Paper Section V-A: take the top 0.1 % pixels of the depth map (the most distant, so
    t ~ 0 there and I ~ A), and among them the pixel with the highest intensity in I.

    Same rule as DCP's, with the depth map in place of the dark channel. Intensity is the
    mean of R, G, B, as in dcp.py (the paper does not define it further).
    """
    flat = depth.ravel()
    n = max(1, int(round(flat.size * top)))
    candidates = np.argpartition(flat, -n)[-n:]                # indices of the n deepest pixels
    pixels = img.reshape(-1, 3)[candidates]
    return pixels[np.argmax(pixels.mean(axis=1))].copy()


# --------------------------------------------------------------------------------------
# 6. Recovery
# --------------------------------------------------------------------------------------

def recover(img: np.ndarray, A: np.ndarray, d: np.ndarray, beta: float = 1.0,
            t_min: float = 0.1, t_max: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """Paper eq. 23:  J = (I - A) / min(max(exp(-beta d), 0.1), 0.9) + A,  clipped to [0, 1].

    t = exp(-beta d) is the haze model's transmission for depth d (homogeneous haze).
    Lower limit 0.1: caps the amplification at 10x (as t0 in DCP). Upper limit 0.9: always
    removes at least a little haze, so near objects are not left untouched (the paper says
    both limits are there to avoid too much noise).
    beta = 1.0 is the paper's default ("in most cases, beta = 1.0 is more than enough").
    Returns (J, t) with t before limiting.
    """
    t = np.exp(-beta * d)
    tc = np.clip(t, t_min, t_max)[..., None]
    return np.clip((img - A) / tc + A, 0.0, 1.0), t


# --------------------------------------------------------------------------------------
# Full method
# --------------------------------------------------------------------------------------

def cap_dehaze_full(img: np.ndarray, r: int = 15, beta: float = 1.0, top: float = 0.001,
                    refine: bool = True, gf_radius: int = 60, gf_eps: float = 1e-4) -> CAPResult:
    """Run steps 1-6 and return all intermediates. refine=False skips the guided filter
    (ablation, as for DCP).

    A is estimated from the refined depth map: the paper picks A "as the depth map of the
    input hazy image has been recovered", i.e. after refinement."""
    v, s = hsv_value_saturation(img)
    d_raw = raw_depth(v, s)
    d_min, d = refine_depth(img, d_raw, r, refine, gf_radius, gf_eps)
    A = atmospheric_light(img, d, top)
    J, t = recover(img, A, d, beta)
    return CAPResult(J, d_raw, d_min, d, A, t)


def cap_dehaze(img: np.ndarray, **kwargs) -> np.ndarray:
    """Dehazed image only (same keyword arguments as cap_dehaze_full)."""
    return cap_dehaze_full(img, **kwargs).J
