"""
clahe.py — Contrast Limited Adaptive Histogram Equalization (CLAHE), written from scratch.

Reference: K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization", Graphics
Gems IV, 1994. The details (tile layout, clip limit scale, redistribution of the clipped
counts, interpolation) follow OpenCV's cv::createCLAHE so that our output can be checked
against it (verify_classical.py). OpenCV is used only for that check, never here.

Why CLAHE improves on global HE (histeq.py):
1. *Adaptive*: the image is cut into a grid of tiles and each tile gets its own
   equalization curve, so a dark corner and a bright window are both stretched, instead of
   one curve dominated by whichever region is largest.
2. *Contrast limited*: plain HE in a flat tile (e.g. a white wall) maps a few nearby levels
   to the whole range and amplifies noise. The slope of the equalization curve equals the
   histogram height, so capping the histogram ("clip limit") caps the contrast gain.
3. *Interpolated*: each pixel blends the curves of the four nearest tile centres
   (bilinear), so no block edges appear at tile borders.

Like HE, CLAHE is applied to the luminance Y only (see histeq.py) and ignores the haze model.
"""

import numpy as np

from histeq import LEVELS, apply_on_luminance, quantize


def _tile_luts(q: np.ndarray, tiles_y: int, tiles_x: int, clip_limit: float,
               levels: int) -> tuple[np.ndarray, int, int]:
    """Clipped-histogram equalization curve for every tile.

    Returns (luts, tile_h, tile_w) with luts of shape (tiles_y, tiles_x, levels).

    Steps:
    1. Padding. If H or W is not a multiple of the grid, the bottom/right edges are padded by
       mirroring (reflect without repeating the edge pixel, OpenCV's BORDER_REFLECT_101) so
       that all tiles have the same size. The padding is only used to build histograms.
    2. Histograms of all tiles at once: give each pixel the id (tile index * levels + level)
       and count ids with one bincount.
    3. Clipping. limit = clip_limit * (pixels per tile) / levels, i.e. clip_limit times the
       height of a perfectly flat histogram. Counts above the limit are cut off.
    4. Redistribution. The cut-off counts ("excess") are spread evenly over all levels, so the
       histogram still sums to the tile size. excess // levels goes to every bin; the
       remainder (< levels) is added one by one to every step-th bin.
       (Bins can end slightly above the limit after this; Zuiderveld's paper iterates, OpenCV
       does a single pass; we do the single pass to match OpenCV.)
    5. Curve: cdf scaled to [0, levels-1] and rounded, as in histeq.equalization_lut but
       without subtracting cdf_min (OpenCV's CLAHE does not do that either).
    """
    h, w = q.shape
    pad_y = 0 if h % tiles_y == 0 else tiles_y - h % tiles_y
    pad_x = 0 if w % tiles_x == 0 else tiles_x - w % tiles_x
    qp = np.pad(q, ((0, pad_y), (0, pad_x)), mode="reflect")    # reflect == BORDER_REFLECT_101
    th, tw = qp.shape[0] // tiles_y, qp.shape[1] // tiles_x
    area = th * tw

    # 2. tile id of every pixel, then one histogram per tile
    tile_row = np.arange(qp.shape[0]) // th
    tile_col = np.arange(qp.shape[1]) // tw
    tile_id = tile_row[:, None] * tiles_x + tile_col[None, :]
    hist = np.bincount((tile_id * levels + qp).ravel(), minlength=tiles_y * tiles_x * levels)
    hist = hist.reshape(tiles_y * tiles_x, levels)

    # 3. clip (limit at least 1, otherwise a tiny tile would clip everything)
    if clip_limit > 0:
        limit = max(int(clip_limit * area / levels), 1)
        excess = np.maximum(hist - limit, 0).sum(axis=1)                  # per tile
        hist = np.minimum(hist, limit)

        # 4. redistribute: equal share to every bin, then the remainder every `step` bins
        hist += (excess // levels)[:, None]
        residual = excess % levels
        step = np.maximum(levels // np.maximum(residual, 1), 1)
        k = np.arange(levels)[None, :]
        hist += ((k % step[:, None] == 0) & (k // step[:, None] < residual[:, None])).astype(hist.dtype)

    # 5. equalization curve of each tile
    cdf = np.cumsum(hist, axis=1)
    luts = np.clip(np.round(cdf * ((levels - 1) / area)), 0, levels - 1)
    return luts.reshape(tiles_y, tiles_x, levels), th, tw


def _interp_weights(n: int, tile: int, n_tiles: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For pixel coordinates 0..n-1 along one axis: the two neighbouring tile indices and the
    weight of the second one.

    Tile centres are at (i + 0.5) * tile. A pixel at x lies between the centres of tiles
    floor(x/tile - 0.5) and that + 1, with weight a = x/tile - 0.5 - floor(...) for the second.
    Pixels outside the outermost centres (image borders) use the edge tile only: the indices
    are clamped to [0, n_tiles-1], so both neighbours are the same tile.
    """
    f = np.arange(n) / tile - 0.5
    i1 = np.floor(f).astype(np.int64)
    a = f - i1
    i2 = np.clip(i1 + 1, 0, n_tiles - 1)
    i1 = np.clip(i1, 0, n_tiles - 1)
    return i1, i2, a


def clahe_channel(ch: np.ndarray, tiles: tuple[int, int] = (8, 8), clip_limit: float = 2.0,
                  levels: int = LEVELS) -> np.ndarray:
    """CLAHE of one float channel in [0, 1]; returns floats in [0, 1].

    tiles      = (rows, columns) of the tile grid; 8 x 8 is the common default (also OpenCV's).
    clip_limit = maximum histogram height relative to a flat histogram; 2.0 is a common
                 choice (scikit-image and OpenCV use other scales, so values are not
                 interchangeable between libraries). <= 0 disables clipping (= plain AHE).

    Every pixel value v at (y, x) is mapped by the four surrounding tile curves and blended:
        out = (1-b) [(1-a) L11(v) + a L12(v)] + b [(1-a) L21(v) + a L22(v)]
    with a, b the horizontal / vertical interpolation weights (_interp_weights).
    The result is kept as a float (not rounded to 8 bits); writing the file rounds it.
    """
    tiles_y, tiles_x = tiles
    q = quantize(ch, levels)
    luts, th, tw = _tile_luts(q, tiles_y, tiles_x, clip_limit, levels)

    y1, y2, b = _interp_weights(q.shape[0], th, tiles_y)
    x1, x2, a = _interp_weights(q.shape[1], tw, tiles_x)
    Y1, Y2 = y1[:, None], y2[:, None]
    X1, X2 = x1[None, :], x2[None, :]
    A, B = a[None, :], b[:, None]

    top = (1 - A) * luts[Y1, X1, q] + A * luts[Y1, X2, q]
    bottom = (1 - A) * luts[Y2, X1, q] + A * luts[Y2, X2, q]
    return ((1 - B) * top + B * bottom) / (levels - 1)


def clahe(img: np.ndarray, tiles: tuple[int, int] = (8, 8), clip_limit: float = 2.0) -> np.ndarray:
    """CLAHE of an RGB image, applied to the luminance Y (colours kept, see histeq.py)."""
    return apply_on_luminance(img, lambda y: clahe_channel(y, tiles, clip_limit))
