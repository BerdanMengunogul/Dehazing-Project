"""
verify_classical.py — checks that the from-scratch classical methods compute what they claim.

Usage (from the project root):   python src/verify_classical.py

Two kinds of reference, neither used by the methods themselves:
- OpenCV, where it implements the same algorithm: cv2.equalizeHist (HE) and cv2.createCLAHE.
  Our code was written to follow the same conventions, so the 8-bit outputs should agree
  up to rounding.
- Slow brute-force versions written straight from the formulas (explicit loops over
  windows) for the box filter, the guided filter (grey and colour guide) and the min filter.
- Python's colorsys (HSV conversion, for CAP) and synthetic haze with known A and depth.
  Being slow and obvious, they are easy to check by reading; the fast versions must match
  them to floating-point precision.

Prints one line per check and exits with status 1 if any check fails.
"""

import colorsys
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cap import THETA0, THETA1, THETA2, cap_dehaze_full, hsv_value_saturation, recover  # noqa: E402
from clahe import clahe_channel  # noqa: E402
from dcp import atmospheric_light, dark_channel, dcp_dehaze_full, min_filter  # noqa: E402
from guided_filter import box_filter, guided_filter_color, guided_filter_gray  # noqa: E402
from histeq import equalize_channel, rgb_to_ycbcr, ycbcr_to_rgb  # noqa: E402
from io_utils import list_images, read_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAZY = ROOT / "data" / "RESIDE-IN" / "test" / "hazy"
rng = np.random.default_rng(0)
failures = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failures.append(name)


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


# ---------------- brute-force references -------------------------------------------------

def window(x, i, j, r):
    """Pixels of x in the (2r+1)^2 window around (i, j), cut to the image."""
    return x[max(i - r, 0): i + r + 1, max(j - r, 0): j + r + 1]


def box_brute(x, r):
    return np.array([[window(x, i, j, r).mean(axis=(0, 1)) for j in range(x.shape[1])]
                     for i in range(x.shape[0])])


def guided_brute(I, p, r, eps):
    """Guided filter by explicit least squares in every window, then averaging (a, b)."""
    h, w = p.shape
    color = I.ndim == 3
    nc = 3 if color else 1
    a = np.zeros((h, w, nc))
    b = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            Iw = window(I, i, j, r).reshape(-1, nc)
            pw = window(p, i, j, r).ravel()
            mu = Iw.mean(axis=0)
            sigma = (Iw - mu).T @ (Iw - mu) / len(pw)           # population covariance
            cov = (Iw - mu).T @ (pw - pw.mean()) / len(pw)
            a[i, j] = np.linalg.solve(sigma + eps * np.eye(nc), cov)
            b[i, j] = pw.mean() - a[i, j] @ mu
    ma, mb = box_brute(a, r), box_brute(b, r)
    Ig = I if color else I[..., None]
    return np.sum(ma * Ig, axis=-1) + mb


def min_brute(x, r):
    return np.array([[window(x, i, j, r).min() for j in range(x.shape[1])] for i in range(x.shape[0])])


# ---------------- checks ----------------------------------------------------------------

def main() -> None:
    paths = list_images(HAZY)[::50]   # 10 SOTS images spread over all scenes
    imgs = [read_rgb(p) for p in paths]
    print(f"using {len(imgs)} SOTS-indoor hazy images + random arrays\n")

    # Colour conversion
    x = rng.random((50, 60, 3))
    err = np.abs(ycbcr_to_rgb(rgb_to_ycbcr(x)) - x).max()
    check("YCbCr round trip", err < 1e-12, f"max error {err:.1e}")

    # HE vs. OpenCV equalizeHist on the 8-bit luminance
    diffs = []
    for img in imgs:
        y8 = to_u8(rgb_to_ycbcr(img)[..., 0])
        ours = to_u8(equalize_channel(y8 / 255.0))
        diffs.append(np.abs(ours.astype(int) - cv2.equalizeHist(y8)).max())
    check("HE vs cv2.equalizeHist", max(diffs) <= 1, f"max level difference {max(diffs)} (of 255)")

    # CLAHE vs. OpenCV createCLAHE (clip 2.0, 8x8 tiles) on the 8-bit luminance
    cv_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    max_d, frac = 0, []
    for img in imgs:
        y8 = to_u8(rgb_to_ycbcr(img)[..., 0])
        ours = to_u8(clahe_channel(y8 / 255.0, (8, 8), 2.0))
        d = np.abs(ours.astype(int) - cv_clahe.apply(y8))
        max_d, frac = max(max_d, d.max()), frac + [(d > 0).mean()]
    check("CLAHE vs cv2.createCLAHE", max_d <= 1,
          f"max level difference {max_d}, pixels differing {100 * np.mean(frac):.3f} %")

    # Box filter: brute force, and cv2.boxFilter in the interior (where no border rule applies)
    x = rng.random((23, 31))
    err = np.abs(box_filter(x, 4) - box_brute(x, 4)).max()
    check("box filter vs brute force", err < 1e-12, f"max error {err:.1e}")
    x3 = rng.random((23, 31, 3))
    err = np.abs(box_filter(x3, 2) - box_brute(x3, 2)).max()
    check("box filter (3 channels) vs brute force", err < 1e-12, f"max error {err:.1e}")
    big = imgs[0][..., 1]
    r = 60
    cv_box = cv2.boxFilter(big, -1, (2 * r + 1, 2 * r + 1), normalize=True)
    err = np.abs(box_filter(big, r) - cv_box)[r:-r, r:-r].max()
    check("box filter r=60 vs cv2.boxFilter (interior)", err < 1e-10, f"max error {err:.1e}")

    # Guided filter, grey and colour guide
    I3 = rng.random((19, 24, 3))
    p = rng.random((19, 24))
    I1 = I3.mean(axis=2)
    for r, eps in [(2, 1e-3), (4, 0.1)]:
        err = np.abs(guided_filter_gray(I1, p, r, eps) - guided_brute(I1, p, r, eps)).max()
        check(f"guided filter grey r={r} eps={eps} vs brute force", err < 1e-10, f"max error {err:.1e}")
        err = np.abs(guided_filter_color(I3, p, r, eps) - guided_brute(I3, p, r, eps)).max()
        check(f"guided filter colour r={r} eps={eps} vs brute force", err < 1e-10, f"max error {err:.1e}")

    # Properties: a constant input stays constant; guide = input with tiny eps keeps the input
    q = guided_filter_color(imgs[0], np.full(imgs[0].shape[:2], 0.3), 60, 1e-4)
    check("guided filter: constant input unchanged", np.abs(q - 0.3).max() < 1e-9, f"max error {np.abs(q - 0.3).max():.1e}")
    g = imgs[0][..., 0]
    q = guided_filter_gray(g, g, 8, 1e-12)
    check("guided filter: guide = input, eps -> 0 is identity", np.abs(q - g).max() < 1e-4,
          f"max error {np.abs(q - g).max():.1e}")

    # Min filter / dark channel
    x = rng.random((21, 26))
    err = np.abs(min_filter(x, 3) - min_brute(x, 3)).max()
    check("min filter vs brute force", err == 0, f"max error {err:.1e}")
    img = imgs[0]
    err = np.abs(dark_channel(img, 15) - min_brute(img.min(axis=2), 7)).max()
    check("dark channel (15x15) vs brute force", err == 0, f"max error {err:.1e}")

    # DCP on a synthetic hazy image with known A: A must be recovered when a region is fully opaque
    clear = imgs[0] * 0.6
    A_true = np.array([0.85, 0.88, 0.92])
    t = np.full(clear.shape[:2], 0.6)
    t[:40, :40] = 0.0                                     # an opaque patch: pixels there equal A
    hazy = clear * t[..., None] + A_true * (1 - t[..., None])
    A_est = atmospheric_light(hazy, dark_channel(hazy, 15))
    check("atmospheric light on synthetic haze", np.abs(A_est - A_true).max() < 1e-12, f"A = {np.round(A_est, 4)}")

    # CAP: V and S equal Python's own HSV conversion (colorsys), pixel by pixel
    px = imgs[0].reshape(-1, 3)[::97]                     # ~3000 pixels, sampled
    ref = np.array([colorsys.rgb_to_hsv(*c)[1:] for c in px])
    v, s = hsv_value_saturation(px[None])
    err = max(np.abs(v[0] - ref[:, 1]).max(), np.abs(s[0] - ref[:, 0]).max())
    check("CAP: HSV value/saturation vs colorsys", err < 1e-12, f"max error {err:.1e}")
    v, s = hsv_value_saturation(np.zeros((2, 2, 3)))
    check("CAP: saturation of black is 0", not s.any() and np.isfinite(s).all(), "no division by zero")

    # CAP recovery inverts the haze model when A and the depth are known (t inside [0.1, 0.9])
    d_true = rng.uniform(0.2, 2.0, clear.shape[:2])     # t = exp(-d) in [0.135, 0.82]
    hazy = clear * np.exp(-d_true)[..., None] + A_true * (1 - np.exp(-d_true)[..., None])
    J, _ = recover(hazy, A_true, d_true)
    err = np.abs(J - clear).max()
    check("CAP: recovery inverts the haze model", err < 1e-12, f"max error {err:.1e}")

    # CAP depth model: a pure grey pixel of brightness v has depth theta0 + theta1 v
    res = cap_dehaze_full(np.full((20, 20, 3), 0.5), refine=False)
    err = np.abs(res.d_raw - (THETA0 + THETA1 * 0.5)).max()
    check("CAP: depth of a grey image", err < 1e-12, f"d = {res.d_raw[0, 0]:.6f}, theta2 = {THETA2}")

    # DCP improves the PSNR over the hazy input on real SOTS images (sanity, not a benchmark)
    gt_dir = HAZY.parent / "GT"
    gains = []
    for path, img in zip(paths, imgs):
        gt = read_rgb(gt_dir / path.name)
        mse = lambda a: np.mean((a - gt) ** 2)  # noqa: E731
        gains.append(10 * np.log10(mse(img) / mse(dcp_dehaze_full(img).J)))
    check("DCP raises PSNR on SOTS sample", np.mean(gains) > 0,
          f"mean gain {np.mean(gains):+.2f} dB, improved on {sum(g > 0 for g in gains)}/{len(gains)} images")
    gains = []
    for path, img in zip(paths, imgs):
        gt = read_rgb(gt_dir / path.name)
        mse = lambda a: np.mean((a - gt) ** 2)  # noqa: E731
        gains.append(10 * np.log10(mse(img) / mse(cap_dehaze_full(img).J)))
    check("CAP raises PSNR on SOTS sample", np.mean(gains) > 0,
          f"mean gain {np.mean(gains):+.2f} dB, improved on {sum(g > 0 for g in gains)}/{len(gains)} images")

    print(f"\n{'all checks passed' if not failures else f'{len(failures)} check(s) FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
