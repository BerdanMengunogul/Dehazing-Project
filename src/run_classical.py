"""
run_classical.py — run the from-scratch classical methods over a folder of hazy images,
save the outputs and time each image.

Usage (from the project root):

    python src/run_classical.py --method all          # he, clahe, dcp, dcp-coarse, cap, cap-coarse
    python src/run_classical.py --method dcp
    python src/evaluate.py --pred results/sots_indoor/dcp --method DCP

For each method it writes <out>/<method>/<same file name as the input>.png and
<out>/<method>/runtime.csv (filename, ms), which src/evaluate.py picks up.

What is timed: the method call only, "NumPy RGB image in memory -> NumPy RGB image", on the
CPU, one image at a time. Reading and writing files is not timed. This is the same span
that src/time_dehazeformer.py times for DehazeFormer, so the runtimes are comparable
(apart from the hardware: CPU here, GPU there).
"""

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cap import cap_dehaze  # noqa: E402
from clahe import clahe  # noqa: E402
from dcp import dcp_dehaze  # noqa: E402
from histeq import histogram_equalization  # noqa: E402
from io_utils import list_images, read_rgb, write_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# key -> (name in the results table, function image -> image). Parameters are the defaults
# documented in each module (paper values), fixed in advance and *not* tuned on SOTS.
METHODS = {
    "he": ("HE", lambda img: histogram_equalization(img, mode="luminance")),
    "clahe": ("CLAHE", lambda img: clahe(img, tiles=(8, 8), clip_limit=2.0)),
    "dcp": ("DCP", lambda img: dcp_dehaze(img)),
    "dcp-coarse": ("DCP (no refinement)", lambda img: dcp_dehaze(img, refine=False)),
    "cap": ("CAP", lambda img: cap_dehaze(img)),
    "cap-coarse": ("CAP (no refinement)", lambda img: cap_dehaze(img, refine=False)),
}


def run(key: str, hazy_dir: Path, out_root: Path, warmup: int) -> None:
    name, fn = METHODS[key]
    out = out_root / key
    paths = list_images(hazy_dir)

    # Untimed warm-up: the first calls pay one-off costs (memory allocation, caches).
    for p in paths[:warmup]:
        fn(read_rgb(p))

    rows = []
    for p in tqdm(paths, desc=name, unit="img"):
        img = read_rgb(p)
        t0 = time.perf_counter()
        result = fn(img)
        rows.append((p.with_suffix(".png").name, (time.perf_counter() - t0) * 1000.0))
        write_rgb(out / p.with_suffix(".png").name, result)

    with open(out / "runtime.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "ms"])
        w.writerows((n, f"{ms:.3f}") for n, ms in rows)
    ms = np.array([r[1] for r in rows])
    print(f"{name}: {len(ms)} images, mean {ms.mean():.1f} ms, median {np.median(ms):.1f} ms -> {out}")
    print(f'  next: python src/evaluate.py --pred {out.relative_to(ROOT).as_posix()} --method "{name}"')


def main() -> None:
    ap = argparse.ArgumentParser(description="Run HE / CLAHE / DCP / CAP on a folder of hazy images.")
    ap.add_argument("--method", required=True, choices=[*METHODS, "all"])
    ap.add_argument("--hazy", type=Path, default=ROOT / "data" / "RESIDE-IN" / "test" / "hazy")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sots_indoor")
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    print(f"CPU: {platform.processor() or platform.machine()}, NumPy {np.__version__}")
    for key in (METHODS if args.method == "all" else [args.method]):
        run(key, args.hazy, args.out.resolve(), args.warmup)


if __name__ == "__main__":
    main()
