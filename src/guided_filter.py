"""
guided_filter.py — the guided filter (He, Sun, Tang, ECCV 2010 / TPAMI 2013), written from scratch.

Used by dcp.py to refine the blocky transmission map so that it follows the edges of the
hazy image. (The original DCP paper used soft matting for this; the guided filter paper
proposes the guided filter as a much faster replacement with similar results.)

Idea. Given a guidance image I and an input p (here: the coarse transmission), assume the
output q is, in every small window w_k of radius r, a *linear function of the guide*:

    q_i = a_k I_i + b_k        for all pixels i in w_k

Because a linear function of I has edges exactly where I has edges (grad q = a grad I), q
inherits the guide's edges. a_k, b_k are chosen to make q as close as possible to p,
with a penalty eps on a_k (ridge regression):

    minimize  sum_{i in w_k} (a_k I_i + b_k - p_i)^2 + eps a_k^2

Solution (ordinary least squares with one regressor):

    a_k = cov_k(I, p) / (var_k(I) + eps),     b_k = mean_k(p) - a_k mean_k(I)

- Where the guide varies a lot inside the window (an edge, var >> eps): a ~ cov/var, the
  output follows the guide's structure -> edges are kept.
- Where the guide is flat (var << eps): a ~ 0, b ~ mean(p) -> the output is p averaged
  (smoothed). So eps decides what counts as "an edge" (in units of intensity^2).

Every pixel is covered by (2r+1)^2 windows, each giving its own (a, b), so the final output
averages them:  q_i = mean_a_i I_i + mean_b_i.

Everything above is a sequence of window means, and each window mean is computed with the
O(1)-per-pixel box filter below, so the filter costs O(N) whatever the radius.
"""

import numpy as np


# --------------------------------------------------------------------------------------
# Box filter: mean over a (2r+1) x (2r+1) window in O(N)
# --------------------------------------------------------------------------------------

def _window_bounds(n: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    """For positions 0..n-1: start (inclusive) and end (exclusive) of the window [i-r, i+r]
    cut to the image, i.e. the window shrinks at the borders instead of padding."""
    i = np.arange(n)
    return np.maximum(i - r, 0), np.minimum(i + r, n - 1) + 1


def _box_sum_axis(x: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Sum over [i-r, i+r] along one axis using a cumulative sum.

    With S(j) = x(0) + ... + x(j-1) (S(0) = 0), the sum of x(lo..hi-1) is S(hi) - S(lo):
    two look-ups per position, independent of r. That is why the guided filter can use a
    radius of 60 at the same cost as a radius of 1.
    """
    n = x.shape[axis]
    lo, hi = _window_bounds(n, r)
    c = np.cumsum(x, axis=axis)
    zero = np.zeros_like(np.take(c, [0], axis=axis))
    c = np.concatenate([zero, c], axis=axis)
    return np.take(c, hi, axis=axis) - np.take(c, lo, axis=axis)


def box_filter(x: np.ndarray, r: int) -> np.ndarray:
    """Mean of x over the (2r+1) x (2r+1) window around each pixel (first two axes).

    The 2-D window sum is separable: sum over rows, then over columns. Near the borders the
    window only covers pixels inside the image, so we divide by the actual number of pixels
    N(i) in each window (same convention as the authors' MATLAB code, which divides by
    boxfilter(ones)). Works for (H, W) and (H, W, C) arrays (each channel separately).
    """
    s = _box_sum_axis(_box_sum_axis(x, r, 0), r, 1)
    h, w = x.shape[:2]
    lo_y, hi_y = _window_bounds(h, r)
    lo_x, hi_x = _window_bounds(w, r)
    count = (hi_y - lo_y)[:, None] * (hi_x - lo_x)[None, :]
    if x.ndim == 3:
        count = count[:, :, None]
    return s / count


# --------------------------------------------------------------------------------------
# Guided filter
# --------------------------------------------------------------------------------------

def guided_filter_gray(guide: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter with a single-channel guide (H, W) and input p (H, W).

    Direct transcription of the formulas in the module docstring:
        var(I)   = mean(I*I) - mean(I)^2
        cov(I,p) = mean(I*p) - mean(I) mean(p)
        a = cov / (var + eps),   b = mean(p) - a mean(I)
        q = mean(a) I + mean(b)
    """
    f = lambda x: box_filter(x, r)  # noqa: E731
    mean_i, mean_p = f(guide), f(p)
    var_i = f(guide * guide) - mean_i * mean_i
    cov_ip = f(guide * p) - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return f(a) * guide + f(b)


def guided_filter_color(guide: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter with a 3-channel guide (H, W, 3) and single-channel input p (H, W).

    Same model with a colour guide: q_i = a_k . I_i + b_k, where a_k is now a 3-vector.
    Least squares gives (TPAMI 2013, Eq. 14):

        a_k = (Sigma_k + eps U)^-1 cov_k(I, p),     b_k = mean_k(p) - a_k . mean_k(I)

    Sigma_k is the 3x3 covariance matrix of the guide's colours in window k and U the 3x3
    identity. Edges that exist only in colour (two regions of equal brightness but different
    hue) are seen by this version but not by the grey one.

    The 3x3 matrix is symmetric, so its inverse is computed per pixel in closed form
    (adjugate / determinant), vectorised over the image instead of looping over pixels.
    """
    f = lambda x: box_filter(x, r)  # noqa: E731
    mean_i = f(guide)                                   # (H, W, 3)
    mean_p = f(p)                                       # (H, W)
    cov_ip = f(guide * p[..., None]) - mean_i * mean_p[..., None]   # (H, W, 3)

    # Covariance entries Sigma_jk = mean(I_j I_k) - mean(I_j) mean(I_k), plus eps on the diagonal
    def cov(j, k):
        return f(guide[..., j] * guide[..., k]) - mean_i[..., j] * mean_i[..., k]
    s_rr, s_rg, s_rb = cov(0, 0) + eps, cov(0, 1), cov(0, 2)
    s_gg, s_gb = cov(1, 1) + eps, cov(1, 2)
    s_bb = cov(2, 2) + eps

    # Inverse of the symmetric matrix [[rr, rg, rb], [rg, gg, gb], [rb, gb, bb]] via cofactors
    i_rr = s_gg * s_bb - s_gb * s_gb
    i_rg = s_gb * s_rb - s_rg * s_bb
    i_rb = s_rg * s_gb - s_gg * s_rb
    i_gg = s_rr * s_bb - s_rb * s_rb
    i_gb = s_rb * s_rg - s_rr * s_gb
    i_bb = s_rr * s_gg - s_rg * s_rg
    det = s_rr * i_rr + s_rg * i_rg + s_rb * i_rb       # > 0: covariance + eps*U is positive definite

    c_r, c_g, c_b = cov_ip[..., 0], cov_ip[..., 1], cov_ip[..., 2]
    a = np.stack([
        i_rr * c_r + i_rg * c_g + i_rb * c_b,
        i_rg * c_r + i_gg * c_g + i_gb * c_b,
        i_rb * c_r + i_gb * c_g + i_bb * c_b,
    ], axis=-1) / det[..., None]
    b = mean_p - np.sum(a * mean_i, axis=-1)
    return np.sum(f(a) * guide, axis=-1) + f(b)


def guided_filter(guide: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Dispatch on the guide: (H, W) -> grey version, (H, W, 3) -> colour version."""
    if guide.ndim == 2:
        return guided_filter_gray(guide, p, r, eps)
    if guide.ndim == 3 and guide.shape[2] == 3:
        return guided_filter_color(guide, p, r, eps)
    raise ValueError(f"guide must be (H, W) or (H, W, 3), got {guide.shape}")
