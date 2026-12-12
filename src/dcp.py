"""
dcp.py — single-image dehazing with the Dark Channel Prior (He, Sun, Tang, CVPR 2009 /
TPAMI 2011), written from scratch, with transmission refinement by our own guided filter
(guided_filter.py) instead of the soft matting of the original paper.

Haze model (STUDY.md section 1):   I(x) = J(x) t(x) + A (1 - t(x))

The prior. In haze-free outdoor images, in most patches that are not sky, at least one
colour channel has some very dark pixels (shadows, colourful objects, dark objects). So the
*dark channel*

    J_dark(x) = min_{y in patch(x)} ( min_{c in R,G,B} J_c(y) )

is close to 0. Haze adds the airlight A (1 - t), which lifts exactly those dark pixels, so
the dark channel of the hazy image is a rough measure of haze thickness.

Pipeline (each step is one function below):
1. dark_channel(I)                      the haze-thickness map
2. atmospheric_light(I, dark)           A: the colour of the haze
3. transmission(I, A)                   t~ = 1 - omega * dark(I / A)   (blocky: patch-wise)
4. guided_filter(I, t~)                 t: t~ refined to follow the image's edges
5. recover(I, A, t)                     J = (I - A) / max(t, t0) + A

Default parameters are those of the DCP paper: 15 x 15 patch, omega = 0.95, t0 = 0.1,
top 0.1 % of the dark channel for A. Guided filter: r = 60, eps = 1e-4 (the values of the
guided filter paper's haze-removal example; to be checked against the TPAMI 2013 PDF).
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from guided_filter import guided_filter


# --------------------------------------------------------------------------------------
# 1. Dark channel
# --------------------------------------------------------------------------------------

def _min_filter_axis(x: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Minimum over [i-r, i+r] along one axis.

    The array is padded with +inf so that pixels outside the image never win the minimum
    (equivalent to cutting the window at the border). sliding_window_view gives a view of
    all windows without copying; .min over the last axis reduces each window.
    Cost O(N r); with r = 7 that is fast enough (a few ms per image).
    """
    pad = [(0, 0)] * x.ndim
    pad[axis] = (r, r)
    xp = np.pad(x, pad, mode="constant", constant_values=np.inf)
    return sliding_window_view(xp, 2 * r + 1, axis=axis).min(axis=-1)


def min_filter(x: np.ndarray, r: int) -> np.ndarray:
    """Minimum over the (2r+1) x (2r+1) square around each pixel (2-D array).

    The minimum over a rectangle is separable: min over the rows of each column window, then
    over the columns. 2 (2r+1) comparisons per pixel instead of (2r+1)^2.
    """
    return _min_filter_axis(_min_filter_axis(x, r, 0), r, 1)


def dark_channel(img: np.ndarray, patch: int = 15) -> np.ndarray:
    """J_dark(x) = min over the patch around x of (min over R, G, B).

    The two minimums commute, so first the per-pixel min over channels (H, W, 3) -> (H, W),
    then the spatial min filter. patch must be odd (a centred square).
    """
    if patch % 2 == 0:
        raise ValueError("patch size must be odd")
    return min_filter(img.min(axis=2), patch // 2)


# --------------------------------------------------------------------------------------
# 2. Atmospheric light
# --------------------------------------------------------------------------------------

def atmospheric_light(img: np.ndarray, dark: np.ndarray, top: float = 0.001) -> np.ndarray:
    """Estimate A (an RGB triple) as in the DCP paper.

    1. Take the top 0.1 % pixels with the brightest dark channel: these are the most
       haze-opaque pixels (where I ~ A because t ~ 0).
    2. Among them, pick the pixel with the highest intensity in the input image and use its
       colour as A.

    Why not simply the brightest pixel of the image? That would often be a white object or
    a lamp, not haze. Restricting to the haze-opaque candidates first avoids that. (Mean of
    R, G, B is used as "intensity"; the paper does not specify further.)
    """
    flat_dark = dark.ravel()
    n = max(1, int(round(flat_dark.size * top)))
    candidates = np.argpartition(flat_dark, -n)[-n:]           # indices of the n largest values
    pixels = img.reshape(-1, 3)[candidates]
    return pixels[np.argmax(pixels.mean(axis=1))].copy()


# --------------------------------------------------------------------------------------
# 3. Transmission
# --------------------------------------------------------------------------------------

def transmission(img: np.ndarray, A: np.ndarray, omega: float = 0.95, patch: int = 15) -> np.ndarray:
    """Coarse transmission t~(x) = 1 - omega * dark_channel(I / A).

    Derivation: divide the haze model by A (per channel): I/A = (J/A) t + 1 - t. Take the
    dark channel of both sides, assuming t is constant in the patch:
        dark(I/A) = t dark(J/A) + 1 - t.
    The prior says dark(J) ~ 0, so dark(J/A) ~ 0 and t = 1 - dark(I/A).

    omega < 1 keeps a little haze on purpose: images look unnatural without any aerial
    perspective, and it also guards against over-estimating the haze.
    The result is constant-ish per patch, so it shows blocks and halos at depth edges;
    refine_transmission() fixes that.
    """
    return 1.0 - omega * dark_channel(img / A, patch)


# --------------------------------------------------------------------------------------
# 4. Refinement
# --------------------------------------------------------------------------------------

def refine_transmission(img: np.ndarray, t_coarse: np.ndarray, r: int = 60, eps: float = 1e-4) -> np.ndarray:
    """Guided-filter the coarse transmission with the hazy RGB image as the guide.

    The true transmission changes where depth changes, which is mostly where the image has
    edges. The guided filter makes t locally a linear function of the image colours, so
    the block edges of t~ disappear and t gets the object outlines of I.
    The colour guide is used (guided_filter_color) so edges between equally bright but
    differently coloured regions also count.
    """
    return guided_filter(img, t_coarse, r, eps)


# --------------------------------------------------------------------------------------
# 5. Recovery
# --------------------------------------------------------------------------------------

def recover(img: np.ndarray, A: np.ndarray, t: np.ndarray, t0: float = 0.1) -> np.ndarray:
    """Invert the haze model:  J = (I - A) / max(t, t0) + A,  then clip to [0, 1].

    t0 = 0.1 bounds the amplification at 10x: where t is near 0 (very dense haze, or the
    sky), I - A is mostly noise and dividing by a tiny t would blow it up.
    """
    t = np.clip(t, t0, 1.0)[..., None]
    return np.clip((img - A) / t + A, 0.0, 1.0)


# --------------------------------------------------------------------------------------
# Full method
# --------------------------------------------------------------------------------------

@dataclass
class DCPResult:
    """Output image plus every intermediate, for figures and the demo."""
    J: np.ndarray            # dehazed image (H, W, 3)
    dark: np.ndarray         # dark channel of the hazy image (H, W)
    A: np.ndarray            # atmospheric light (3,)
    t_coarse: np.ndarray     # transmission before refinement (H, W)
    t: np.ndarray            # transmission used for recovery (H, W)


def dcp_dehaze_full(img: np.ndarray, patch: int = 15, omega: float = 0.95, t0: float = 0.1,
                    top: float = 0.001, refine: bool = True, gf_radius: int = 60,
                    gf_eps: float = 1e-4) -> DCPResult:
    """Run steps 1-5 and return all intermediates. refine=False skips the guided filter
    (the ablation "DCP without refinement", to show what the guided filter adds)."""
    dark = dark_channel(img, patch)
    A = atmospheric_light(img, dark, top)
    t_coarse = transmission(img, A, omega, patch)
    t = refine_transmission(img, t_coarse, gf_radius, gf_eps) if refine else t_coarse
    return DCPResult(recover(img, A, t, t0), dark, A, t_coarse, t)


def dcp_dehaze(img: np.ndarray, **kwargs) -> np.ndarray:
    """Dehazed image only (same keyword arguments as dcp_dehaze_full)."""
    return dcp_dehaze_full(img, **kwargs).J
