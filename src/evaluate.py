"""
evaluate.py — full-reference evaluation of one method's outputs against the ground truth.

Usage (from the project root):

    python src/evaluate.py --pred results/sots_indoor/dcp --method DCP
    python src/evaluate.py --pred data/RESIDE-IN/test/hazy --method "Hazy input"

For every image in --pred it finds the ground-truth file with the same name in --gt
(default: SOTS-indoor GT), computes PSNR, SSIM and CIEDE2000, and writes

    results/per_image/<method>.csv   one row per image (kept for the per-haze-level analysis)
    results/metrics.csv              one summary row per method (mean over all images);
                                     re-running a method replaces its row, other rows stay.

Runtime is *not* measured here: this script only sees finished output files. The script
that runs a method times it and writes `runtime.csv` (columns: filename, ms) into the
output folder; if that file exists, its values are merged in and averaged. Keeping the
timing next to the method means the cost of reading/writing files and of computing the
metrics is never counted as the method's runtime.

All methods (classical and DehazeFormer) are scored by this same script, so the numbers
in the comparison table are computed in exactly the same way.
"""

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity
from tqdm import tqdm

# Allow `python src/evaluate.py` from the project root as well as imports from other src/ files.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from io_utils import list_images, read_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GT = ROOT / "data" / "RESIDE-IN" / "test" / "GT"
RESULTS = ROOT / "results"
SUMMARY_CSV = RESULTS / "metrics.csv"


# --------------------------------------------------------------------------------------
# Metrics. Inputs are float RGB images in [0, 1] of identical shape (H, W, 3).
# --------------------------------------------------------------------------------------

def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB. Higher is better.

        MSE  = mean over all pixels and all 3 channels of (pred - gt)^2
        PSNR = 10 * log10(MAX^2 / MSE),   MAX = 1 because images are in [0, 1]

    It measures pixel-wise error on a log scale: halving the MSE adds ~3 dB. It is computed
    on the RGB image, as in the DehazeFormer evaluation (their test.py), so the numbers are
    comparable to the paper. Identical images have MSE = 0 and PSNR = +inf.
    """
    mse = float(np.mean((pred - gt) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10(1.0 / mse)


def ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    """Structural similarity index (Wang et al., 2004), in [-1, 1]. Higher is better.

    For two local windows x (pred) and y (gt):

        SSIM(x, y) = (2 mu_x mu_y + C1)(2 sigma_xy + C2) / ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))

    i.e. the product of a luminance term (means), a contrast term (standard deviations) and a
    structure term (correlation). C1 = (0.01 L)^2, C2 = (0.03 L)^2 with L = 1 keep the
    fractions stable in flat regions. The window slides over the image and the map is averaged.

    Implementation: scikit-image's structural_similarity (a library, not own code), set up
    exactly as in the original paper: 11x11 Gaussian window with sigma = 1.5, population
    (not sample) covariance. It is computed per RGB channel and the three values are averaged.

    Note: DehazeFormer's own test.py first downsamples both images so the short side is
    ~256 px before SSIM. We do not, and use the full-resolution images for every method, so
    our SSIM for DehazeFormer can differ slightly from the value printed by test.py / the paper.
    """
    return float(structural_similarity(
        pred, gt, data_range=1.0, channel_axis=2,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def ciede2000(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean CIEDE2000 colour difference (Sharma et al., 2005). Lower is better.

    1. Convert both images from sRGB to CIELAB (D65 white point). Lab is designed so that
       distances roughly match how different two colours *look* to a person.
    2. For each pixel compute Delta E_00, which improves on the plain Euclidean Lab distance with
       corrections for lightness, chroma and hue (and a rotation term for blues).
       Rule of thumb: Delta E_00 ~ 1 is just noticeable, > 5 is clearly a different colour.
    3. Average over all pixels.

    PSNR and SSIM do not specifically capture colour casts; dehazing methods (DCP in particular)
    often shift colours, which is why this metric is included. scikit-image provides rgb2lab
    and deltaE_ciede2000 (library code, cited as such).
    """
    return float(np.mean(deltaE_ciede2000(rgb2lab(gt), rgb2lab(pred))))


# --------------------------------------------------------------------------------------
# Folder evaluation
# --------------------------------------------------------------------------------------

def parse_sots_name(stem: str) -> tuple[str, str]:
    """SOTS names are '<scene>_<haze setting>', e.g. '1400_3' -> ('1400', '3').

    Stored per image so results can later be grouped by haze setting (Phase 2, step 9).
    Names that do not follow the pattern give empty fields.
    """
    parts = stem.split("_")
    return (parts[0], parts[1]) if len(parts) == 2 else ("", "")


def load_runtimes(pred_dir: Path) -> dict[str, float]:
    """Read <pred_dir>/runtime.csv (columns filename, ms) if it exists, keyed by file stem."""
    path = pred_dir / "runtime.csv"
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    return {Path(f).stem: float(ms) for f, ms in zip(df["filename"], df["ms"])}


def score_pair(pred_path: Path, gt_path: Path) -> dict:
    """Read one output/GT pair and compute all three metrics for it.

    A top-level function (not a closure) so that worker processes can receive it.
    A size mismatch is an error: comparing differently sized images is meaningless.
    """
    pred, gt = read_rgb(pred_path), read_rgb(gt_path)
    if pred.shape != gt.shape:
        raise ValueError(f"size mismatch for {pred_path.name}: {pred.shape} vs GT {gt.shape}")
    scene, haze = parse_sots_name(pred_path.stem)
    return {
        "filename": pred_path.name,
        "scene": scene,
        "haze_setting": haze,
        "psnr": psnr(pred, gt),
        "ssim": ssim(pred, gt),
        "ciede2000": ciede2000(pred, gt),
    }


def evaluate_folder(pred_dir: Path, gt_dir: Path, workers: int = 0) -> pd.DataFrame:
    """Score every image in pred_dir against the same-named image in gt_dir.

    Images are matched by file stem, so 'x.png' vs. 'x.jpg' still pairs up. A missing GT is
    an error rather than a silent skip, because a skipped image would make the average
    quietly incomparable between methods.

    SSIM and CIEDE2000 take ~0.5 s per 620x460 image, i.e. ~5 min for SOTS on one core.
    Every image is independent, so the pairs are spread over `workers` processes
    (0 = one per CPU core). The metrics are deterministic, so the result does not depend on
    the number of workers; only the wall-clock time does.
    """
    gt_by_stem = {p.stem: p for p in list_images(gt_dir)}
    preds = list_images(pred_dir)
    if not preds:
        raise SystemExit(f"no images found in {pred_dir}")
    missing = [p.name for p in preds if p.stem not in gt_by_stem]
    if missing:
        raise SystemExit(f"no ground truth in {gt_dir} for {len(missing)} file(s), e.g. {missing[0]}")
    gts = [gt_by_stem[p.stem] for p in preds]

    workers = workers or os.cpu_count() or 1
    if workers == 1:
        rows = [score_pair(p, g) for p, g in tqdm(zip(preds, gts), total=len(preds), desc="evaluating", unit="img")]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # map() returns results in input order, so rows stay aligned with `preds`.
            rows = list(tqdm(pool.map(score_pair, preds, gts, chunksize=4),
                             total=len(preds), desc=f"evaluating ({workers} processes)", unit="img"))

    df = pd.DataFrame(rows)
    runtimes = load_runtimes(pred_dir)
    df["runtime_ms"] = [runtimes.get(p.stem, np.nan) for p in preds]
    return df


def summarize(per_image: pd.DataFrame, method: str) -> dict:
    """Mean of each metric over all images. Runtime stays empty (NaN) when no timings exist.

    The number of GT images is also recorded: n_images < 500 on SOTS-indoor means the method
    was evaluated on a subset, which the table must make visible.
    """
    return {
        "method": method,
        "n_images": len(per_image),
        "psnr": per_image["psnr"].mean(),
        "ssim": per_image["ssim"].mean(),
        "ciede2000": per_image["ciede2000"].mean(),
        "runtime_ms": per_image["runtime_ms"].mean(),   # pandas skips NaN; all-NaN -> NaN
    }


def update_summary(row: dict, path: Path = SUMMARY_CSV) -> pd.DataFrame:
    """Insert or replace this method's row in the summary CSV and return the whole table."""
    table = pd.read_csv(path) if path.is_file() and path.stat().st_size > 0 else pd.DataFrame()
    if not table.empty:
        table = table[table["method"] != row["method"]]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.4f")
    return table


def safe_name(method: str) -> str:
    """Method name -> file name: 'DCP (guided)' -> 'DCP_guided'."""
    keep = "".join(c if c.isalnum() or c in "-_" else "_" for c in method)
    return "_".join(filter(None, keep.split("_")))


def main() -> None:
    ap = argparse.ArgumentParser(description="PSNR / SSIM / CIEDE2000 (+ runtime) of a folder of outputs vs. GT.")
    ap.add_argument("--pred", required=True, type=Path, help="folder with the method's output images")
    ap.add_argument("--method", required=True, help="method name used in the CSV tables")
    ap.add_argument("--gt", type=Path, default=DEFAULT_GT, help=f"ground-truth folder (default: {DEFAULT_GT})")
    ap.add_argument("--summary", type=Path, default=SUMMARY_CSV, help="summary CSV to update")
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (0 = one per CPU core, 1 = no parallelism)")
    args = ap.parse_args()

    per_image = evaluate_folder(args.pred, args.gt, args.workers)
    per_image_path = RESULTS / "per_image" / f"{safe_name(args.method)}.csv"
    per_image_path.parent.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(per_image_path, index=False, float_format="%.4f")

    row = summarize(per_image, args.method)
    table = update_summary(row, args.summary)
    print(f"\nper-image results: {per_image_path}")
    print(f"summary table:     {args.summary}\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
