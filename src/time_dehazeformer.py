"""
time_dehazeformer.py — measure DehazeFormer's runtime per image on SOTS-indoor.

The official test.py (third_party/DehazeFormer, run unmodified for the quality numbers)
does not measure time. This script *imports* the third-party model definition, without
changing it, and times inference only. It writes `runtime.csv` (filename, ms) into the
folder with test.py's outputs, where src/evaluate.py picks it up.

Usage (from the project root, after test.py has been run for the variant):

    python src/time_dehazeformer.py --model dehazeformer-b

What is timed, per image: NumPy RGB image in memory -> GPU -> network -> back to a NumPy
image. That is the same "array in, array out" span that is timed for the classical
methods, so the comparison is fair. Reading/writing files is not timed, for any method.

GPU timing details (why each one matters):
- Warm-up: the first CUDA calls include one-off costs (context creation, cuDNN choosing
  kernels, memory allocation). A few untimed warm-up passes stop those from being counted.
- torch.cuda.synchronize(): CUDA kernels run asynchronously, so without it the timer would
  stop as soon as the work was *queued*, not when it finished. (Copying the output back to
  the CPU also forces this, but synchronizing explicitly makes the intent clear.)
- torch.no_grad(): inference does not need gradients; it is how test.py runs too.
"""

import argparse
import csv
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DF_DIR = ROOT / "third_party" / "DehazeFormer"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(DF_DIR))   # makes the third-party `models` package importable

from io_utils import list_images, read_rgb  # noqa: E402

with warnings.catch_warnings():
    warnings.simplefilter("ignore")   # timm's deprecation warning for timm.models.layers
    import models as df_models        # noqa: E402  (third-party: DehazeFormer, MIT)


def load_network(model: str, exp: str = "indoor") -> torch.nn.Module:
    """Build the network and load the pretrained weights, the same way test.py does.

    The checkpoint was saved from a DataParallel-wrapped model, so every key starts with
    'module.' (7 characters); test.py's `single()` strips it, and so do we.
    """
    net = getattr(df_models, model.replace("-", "_"))()
    ckpt = torch.load(DF_DIR / "saved_models" / exp / f"{model}.pth", map_location="cpu")
    state = OrderedDict((k[7:], v) for k, v in ckpt["state_dict"].items())
    net.load_state_dict(state)
    return net.cuda().eval()


@torch.no_grad()
def dehaze(net: torch.nn.Module, img: np.ndarray) -> np.ndarray:
    """One image through the network, with test.py's pre- and post-processing.

    test.py scales inputs from [0, 1] to [-1, 1] (x*2 - 1), clamps the output to [-1, 1]
    and maps it back with y*0.5 + 0.5. HWC NumPy <-> 1xCxHxW tensor conversions included.
    """
    x = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32)).cuda() * 2 - 1
    y = net(x).clamp_(-1, 1) * 0.5 + 0.5
    torch.cuda.synchronize()
    return y[0].cpu().numpy().transpose(1, 2, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Time DehazeFormer inference per image.")
    ap.add_argument("--model", default="dehazeformer-b")
    ap.add_argument("--hazy", type=Path, default=ROOT / "data" / "RESIDE-IN" / "test" / "hazy")
    ap.add_argument("--out", type=Path, default=None,
                    help="folder for runtime.csv (default: test.py's output folder for this model)")
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()
    out = args.out or ROOT / "results" / "dehazeformer_official" / "RESIDE-IN" / args.model / "imgs"
    out.mkdir(parents=True, exist_ok=True)

    torch.backends.cudnn.benchmark = True   # every SOTS image has the same size, so tuning once pays off
    net = load_network(args.model)
    paths = list_images(args.hazy)
    imgs = [read_rgb(p) for p in paths]      # loaded beforehand: file I/O is not timed

    for img in imgs[: args.warmup]:
        dehaze(net, img)

    rows = []
    for p, img in zip(paths, imgs):
        t0 = time.perf_counter()
        dehaze(net, img)
        rows.append((p.name, (time.perf_counter() - t0) * 1000.0))

    with open(out / "runtime.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "ms"])
        w.writerows((name, f"{ms:.3f}") for name, ms in rows)
    ms = np.array([r[1] for r in rows])
    print(f"{args.model} on {torch.cuda.get_device_name(0)}: {len(ms)} images, "
          f"mean {ms.mean():.1f} ms, median {np.median(ms):.1f} ms -> {out / 'runtime.csv'}")


if __name__ == "__main__":
    main()
