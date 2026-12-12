"""
histeq.py — global histogram equalization (HE), written from scratch.

HE is a *contrast-enhancement* baseline, not a dehazing method: it ignores the haze model
I = J t + A (1 - t) completely and only redistributes the grey levels. It is in the
comparison to show how much a physical model (DCP) or learning (DehazeFormer) adds on top
of "just stretch the contrast".

Colour handling. HE is applied to the **luminance** only (Y of YCbCr, ITU-R BT.601), and the
two chroma channels Cb, Cr are kept. Equalizing R, G and B separately would stretch each
channel by a different curve and shift the colours (a grey pixel would no longer be grey).
The same luminance helpers are used by clahe.py, so HE and CLAHE differ only in the
equalization itself.

Convention (see io_utils.py): images are float64 RGB arrays of shape (H, W, 3) in [0, 1].
"""

import numpy as np

# ITU-R BT.601 luma weights. Green dominates because the eye is most sensitive to it.
KR, KG, KB = 0.299, 0.587, 0.114

LEVELS = 256   # 8-bit grey levels: the input images are 8-bit PNGs, so nothing is lost


# --------------------------------------------------------------------------------------
# Colour conversion (BT.601, "analog" form: Y in [0, 1], Cb and Cr centred on 0)
# --------------------------------------------------------------------------------------

def rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:
    """RGB -> YCbCr (BT.601).

        Y  = 0.299 R + 0.587 G + 0.114 B          (brightness)
        Cb = (B - Y) / 1.772                       (blue-difference, in [-0.5, 0.5])
        Cr = (R - Y) / 1.402                       (red-difference,  in [-0.5, 0.5])

    1.772 = 2 (1 - KB) and 1.402 = 2 (1 - KR) scale the differences into [-0.5, 0.5].
    Separating brightness from colour lets us change contrast without changing hue.
    """
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = KR * r + KG * g + KB * b
    cb = (b - y) / (2.0 * (1.0 - KB))
    cr = (r - y) / (2.0 * (1.0 - KR))
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    """Exact inverse of rgb_to_ycbcr: solve the three equations above for R, G, B.

        R = Y + 1.402 Cr,   B = Y + 1.772 Cb,   G = (Y - 0.299 R - 0.114 B) / 0.587

    Not clipped here: the caller decides (after a contrast change, Y with the old Cb/Cr can
    fall slightly outside the RGB cube).
    """
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    r = y + 2.0 * (1.0 - KR) * cr
    b = y + 2.0 * (1.0 - KB) * cb
    g = (y - KR * r - KB * b) / KG
    return np.stack([r, g, b], axis=-1)


def apply_on_luminance(img: np.ndarray, fn) -> np.ndarray:
    """Run a single-channel operation `fn` on Y only and put the colour back.

    RGB -> YCbCr, Y' = fn(Y), (Y', Cb, Cr) -> RGB, clip to [0, 1].
    Clipping is needed because a brighter Y with unchanged Cb/Cr can leave the RGB gamut
    (e.g. a saturated red pushed brighter would need R > 1).
    """
    ycc = rgb_to_ycbcr(img)
    ycc[..., 0] = fn(ycc[..., 0])
    return np.clip(ycbcr_to_rgb(ycc), 0.0, 1.0)


def quantize(ch: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    """Float channel in [0, 1] -> integer grey levels 0..levels-1 (rounded, then clipped).

    Histograms need discrete levels. Rounding (not truncating) gives the nearest level.
    """
    return np.clip(np.round(ch * (levels - 1)), 0, levels - 1).astype(np.int64)


# --------------------------------------------------------------------------------------
# Histogram equalization
# --------------------------------------------------------------------------------------

def equalization_lut(q: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    """Look-up table (level -> new level, as floats) that equalizes the histogram of q.

    Math (Gonzalez & Woods, "Digital Image Processing", ch. 3):
        h(k)   = number of pixels with level k                    (histogram)
        cdf(k) = h(0) + ... + h(k)                                (cumulative histogram)
        T(k)   = (cdf(k) - cdf_min) / (N - cdf_min) * (L - 1)

    N = number of pixels, L = number of levels, cdf_min = cdf of the darkest level that
    actually occurs. Why it works: if the levels were continuous, T(X) for a random pixel
    value X is uniformly distributed (the CDF of a variable, applied to that variable, is
    uniform), so the output uses the whole range with equal frequency. With discrete levels
    the result is only approximately flat. Subtracting cdf_min makes the darkest occurring
    level map to 0, so the full output range [0, L-1] is used.

    The LUT is rounded to integer levels, which is what "equalize an 8-bit image" means
    and what OpenCV's equalizeHist does (used as a check in verify_classical.py).
    """
    hist = np.bincount(q.ravel(), minlength=levels)
    cdf = np.cumsum(hist)
    n = q.size
    cdf_min = cdf[np.flatnonzero(hist)[0]]
    if n == cdf_min:                     # constant image: nothing to stretch
        return np.arange(levels, dtype=np.float64)
    lut = (cdf - cdf_min) / (n - cdf_min) * (levels - 1)
    return np.clip(np.round(lut), 0, levels - 1)


def equalize_channel(ch: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    """Histogram-equalize one float channel in [0, 1]; returns floats in [0, 1]."""
    q = quantize(ch, levels)
    return equalization_lut(q, levels)[q] / (levels - 1)


def histogram_equalization(img: np.ndarray, mode: str = "luminance") -> np.ndarray:
    """Global HE of an RGB image.

    mode = "luminance" (default, used in the results table): equalize Y, keep Cb/Cr.
    mode = "rgb": equalize R, G, B independently. Only for comparison: it changes colours,
    because each channel gets its own curve.
    """
    if mode == "luminance":
        return apply_on_luminance(img, equalize_channel)
    if mode == "rgb":
        return np.stack([equalize_channel(img[..., c]) for c in range(3)], axis=-1)
    raise ValueError(f"unknown mode: {mode}")
