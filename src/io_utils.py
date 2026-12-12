"""
io_utils.py — image reading/writing and file listing shared by all scripts in src/.

Convention used everywhere in this project:
    an image in memory is a NumPy array of shape (H, W, 3), dtype float64,
    channel order **RGB**, values in **[0, 1]**.

OpenCV reads and writes BGR uint8, so every conversion between the two worlds happens
here and nowhere else. That keeps the methods and the metrics free of colour-order bugs.
"""

from pathlib import Path

import cv2
import numpy as np

# File types treated as images when listing a folder.
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image file as float64 RGB in [0, 1].

    Steps:
    1. cv2.imread gives BGR uint8 (or uint16 for 16-bit PNGs). IMREAD_UNCHANGED keeps the bit
       depth so that dividing by the dtype's maximum maps the full range to [0, 1].
    2. Grayscale files are expanded to 3 identical channels and an alpha channel, if any, is
       dropped, so every caller can rely on shape (H, W, 3).
    3. BGR -> RGB, because scikit-image (SSIM, Lab conversion) and matplotlib expect RGB.

    np.fromfile + cv2.imdecode is used instead of cv2.imread(path) because cv2.imread cannot
    open paths with non-ASCII characters on Windows.
    """
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"could not read image: {path}")
    max_val = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
    img = img.astype(np.float64) / max_val
    if img.ndim == 2:                       # grayscale -> 3 channels
        img = np.repeat(img[:, :, None], 3, axis=2)
    elif img.shape[2] == 4:                 # BGRA -> BGR (alpha is irrelevant here)
        img = img[:, :, :3]
    return img[:, :, ::-1].copy()           # BGR -> RGB (copy makes the array contiguous)


def write_rgb(path: str | Path, img: np.ndarray) -> None:
    """Write a float RGB image in [0, 1] as an 8-bit file (format chosen by the extension).

    Values are clipped to [0, 1] first: dehazing formulas such as J = (I - A)/t + A can
    overshoot. Then x*255 is *rounded* (not truncated) to the nearest integer, which is the
    smallest possible quantisation error, and the channels are flipped back to BGR for OpenCV.
    Parent folders are created when missing.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)[:, :, ::-1]
    ok, buf = cv2.imencode(path.suffix, out)
    if not ok:
        raise IOError(f"could not encode image: {path}")
    buf.tofile(str(path))


def list_images(folder: str | Path) -> list[Path]:
    """All image files directly inside `folder` (not recursive), sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a folder: {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
