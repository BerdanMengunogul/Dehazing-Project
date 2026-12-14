"""
demo.py — Gradio demo: upload a hazy image, see every method side by side with its runtime.

Usage (from the project root, with the venv active):

    python src/demo.py                 # opens http://127.0.0.1:7860
    python src/demo.py --share         # also a temporary public gradio.live link

Methods shown: HE, CLAHE, DCP and CAP (both with our guided filter) and DehazeFormer (T, S or B, indoor
weights, chosen in the UI). The functions and parameters are exactly those used for the
SOTS-indoor results (src/run_classical.py, src/time_dehazeformer.py): nothing is re-tuned.

What the runtimes mean. The timed span is the same as in the evaluation scripts:
NumPy RGB image in memory -> NumPy RGB image, file I/O excluded. The classical methods run
on the CPU, DehazeFormer on the GPU, so the numbers compare *these implementations on this
laptop*, not the algorithms in the abstract. Every method is run once untimed on the same
image before the timed run: a first call includes one-off costs (for DehazeFormer: CUDA
kernel loading and GPU memory allocation at a new image size; for the NumPy methods: memory
allocation and cold caches) that would otherwise be counted. In a first test without this,
the classical methods measured 2-3x slower than in the batch run; with it, the demo's
runtimes on SOTS images match the results table.

Large uploads are shrunk (longest side <= the "max side" slider, default 1024 px) before any
method runs, because DCP's guided filter and DehazeFormer's attention both cost time and
memory in proportion to the number of pixels. All methods always get the same image.

Note: the DehazeFormer weights are the *indoor* ones (trained on RESIDE ITS). On outdoor
photographs they are outside their training distribution, which is part of what the demo
can show.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_classical import METHODS  # noqa: E402  (same functions + parameters as the results)
from time_dehazeformer import dehaze as df_dehaze, load_network  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAZY_DIR = ROOT / "data" / "RESIDE-IN" / "test" / "hazy"
# The four images of the results figures (README section 6), if the dataset is present.
EXAMPLES = ["1403_1.png", "1405_8.png", "1429_10.png", "1416_1.png"]
VARIANTS = ["dehazeformer-t", "dehazeformer-s", "dehazeformer-b"]

_networks: dict[str, torch.nn.Module] = {}   # loaded once per variant, then reused


def get_network(variant: str) -> torch.nn.Module:
    """Load a DehazeFormer variant on first use and keep it in GPU memory afterwards."""
    if variant not in _networks:
        _networks[variant] = load_network(variant)
    return _networks[variant]


def limit_size(img: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink so that the longest side is at most max_side (aspect ratio kept).

    INTER_AREA averages all source pixels that fall into each target pixel, which is the
    standard choice for downscaling (no aliasing). Images already small enough are untouched.
    """
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    size = (max(1, round(w * scale)), max(1, round(h * scale)))   # cv2 wants (width, height)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def timed(fn, img: np.ndarray) -> tuple[np.ndarray, float]:
    """Run fn(img) once untimed (warm-up, see module docstring), then once timed.
    Returns (result clipped to [0, 1], milliseconds of the timed run)."""
    fn(img)
    t0 = time.perf_counter()
    out = fn(img)
    ms = (time.perf_counter() - t0) * 1000.0
    return np.clip(out, 0.0, 1.0), ms


def run_all(upload: np.ndarray | None, variant: str, max_side: float):
    """Gradio callback: hazy uint8 RGB image -> 6 output images (with labels) + runtime table."""
    if upload is None:
        raise gr.Error("Upload a hazy image first (or click one of the examples).")
    if upload.ndim == 2:                           # grayscale upload -> 3 channels
        upload = np.repeat(upload[:, :, None], 3, axis=2)
    original = upload.shape[:2]
    # Same in-memory convention as the rest of src/ (io_utils.py): float64 RGB in [0, 1].
    img = limit_size(upload[:, :, :3].astype(np.float64) / 255.0, int(max_side))

    results = [("Hazy input", img, None)]
    for key in ("he", "clahe", "dcp", "cap"):
        name, fn = METHODS[key]
        out, ms = timed(fn, img)
        results.append((name, out, ms))

    net = get_network(variant)
    out, ms = timed(lambda x: df_dehaze(net, x), img)
    df_name = "DehazeFormer-" + variant.split("-")[1].upper()
    results.append((df_name, out, ms))

    images = [
        gr.update(value=(out * 255).round().astype(np.uint8),
                  label=name if ms is None else f"{name} — {ms:.0f} ms")
        for name, out, ms in results
    ]
    h, w = img.shape[:2]
    resized = "" if (h, w) == original else f" (shrunk from {original[1]} × {original[0]})"
    rows = "\n".join(
        f"| {name} | {ms:.1f} | {'GPU' if name.startswith('DehazeFormer') else 'CPU'} |"
        for name, _, ms in results[1:])
    table = (f"Processed size: **{w} × {h}** px{resized}\n\n"
             "| Method | Runtime (ms) | Device |\n|---|---:|---|\n" + rows)
    return (*images, table)


def build_ui() -> gr.Blocks:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU found"
    with gr.Blocks(title="Single-image dehazing demo") as ui:
        gr.Markdown(
            "# Single-image dehazing: classical priors vs. DehazeFormer\n"
            "Upload a hazy image. It is processed by histogram equalization, CLAHE, the Dark "
            "Channel Prior, the Color Attenuation Prior (both with our own guided filter) and "
            "DehazeFormer (indoor weights). "
            f"Runtimes: classical methods on the CPU, DehazeFormer on the GPU ({gpu}); "
            "file I/O not included. These are single runs and vary with whatever else the "
            "machine is doing; the benchmark numbers are the 500-image means in the README.")
        with gr.Row():
            with gr.Column(scale=2):
                upload = gr.Image(label="Hazy image", type="numpy", image_mode="RGB",
                                  sources=["upload", "clipboard"])
            with gr.Column(scale=1):
                variant = gr.Dropdown(VARIANTS, value="dehazeformer-b", label="DehazeFormer variant")
                max_side = gr.Slider(256, 2048, value=1024, step=64,
                                     label="Max side (px): larger images are shrunk first")
                button = gr.Button("Dehaze", variant="primary")
                table = gr.Markdown()
        names = ["Hazy input", "HE", "CLAHE", "DCP", "CAP", "DehazeFormer"]
        with gr.Row():
            outputs = [gr.Image(label=n, interactive=False, show_download_button=True)
                       for n in names]
        examples = [[str(HAZY_DIR / f)] for f in EXAMPLES if (HAZY_DIR / f).exists()]
        if examples:
            gr.Examples(examples, inputs=[upload],
                        label="SOTS-indoor examples (from the results figures; 1416_1 is the DCP failure case)")
        button.click(run_all, [upload, variant, max_side], [*outputs, table])
    return ui


def main() -> None:
    ap = argparse.ArgumentParser(description="Gradio dehazing demo.")
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("DehazeFormer needs a CUDA GPU here (see README, Setup).")
    get_network("dehazeformer-b")                 # load the default model before the first request
    build_ui().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
