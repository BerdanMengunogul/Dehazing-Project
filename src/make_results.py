"""
make_results.py — step 5: the results table and the side-by-side figures, built only from
files that earlier steps already wrote. Nothing is re-scored here.

Usage (from the project root, after run_classical.py, time_dehazeformer.py / test.py and
evaluate.py have been run for every method):

    python src/make_results.py

Inputs
    results/metrics.csv                  one row per method (written by evaluate.py)
    results/per_image/<method>.csv       per-image scores (written by evaluate.py)
    data/RESIDE-IN/test/hazy, .../GT     SOTS-indoor
    results/sots_indoor/<he|clahe|dcp|cap>   classical outputs (run_classical.py)
    results/dehazeformer_official/RESIDE-IN/dehazeformer-b/imgs   DehazeFormer-B outputs

Outputs
    results/results_table.md             the comparison table (Markdown, for README/slides)
    results/figures/compare_<name>.png   one row per image: hazy | HE | CLAHE | DCP | CAP | DehazeFormer-B | GT
    results/figures/compare_all.png      the four rows in one figure
    results/figures/dcp_failure_<name>.png  why DCP fails on the failure image (dark channels,
                                         transmission), recomputed with src/dcp.py

How the example images are chosen. A fixed rule on the per-image CSVs, so the figures are not
hand-picked to flatter any method; each image comes from a different scene:
    1. DCP's best image          (highest DCP PSNR)      -> the prior holds
    2. DCP's median image        (median DCP PSNR)       -> a typical result
    3. densest haze              (lowest PSNR of the hazy input itself)
    4. DCP's worst image         (lowest DCP PSNR)       -> the failure case (scene 1416,
                                                            white table and wall, STUDY.md §5)
--images overrides the rule, e.g. --images 1416_1 1400_3.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # file output only; no window needed
import matplotlib.pyplot as plt           # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcp import dark_channel, dcp_dehaze_full  # noqa: E402
from io_utils import read_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "data" / "RESIDE-IN" / "test"

# Columns of the comparison figure: (title, folder of output images, per-image CSV stem).
# DehazeFormer-B is shown because it is the best of the three sizes; T and S look the same
# at slide size and are in the table.
COLUMNS = [
    ("Hazy input", DATA / "hazy", "Hazy_input"),
    ("HE", RES / "sots_indoor" / "he", "HE"),
    ("CLAHE", RES / "sots_indoor" / "clahe", "CLAHE"),
    ("DCP", RES / "sots_indoor" / "dcp", "DCP"),
    ("CAP", RES / "sots_indoor" / "cap", "CAP"),
    ("DehazeFormer-B", RES / "dehazeformer_official" / "RESIDE-IN" / "dehazeformer-b" / "imgs",
     "DehazeFormer-B"),
    ("Ground truth", DATA / "GT", None),
]

# Table: method name in metrics.csv -> (label in the table, where it runs). The order is the
# order of the rows: baseline, contrast enhancement, prior-based, learned.
TABLE_ROWS = {
    "Hazy input": ("Hazy input (no dehazing)", ""),
    "HE": ("HE (luminance)", "CPU"),
    "CLAHE": ("CLAHE (luminance)", "CPU"),
    "DCP (no refinement)": ("DCP without refinement", "CPU"),
    "DCP": ("DCP + own guided filter", "CPU"),
    "CAP (no refinement)": ("CAP without guided filter", "CPU"),
    "CAP": ("CAP + own guided filter", "CPU"),
    "DehazeFormer-T": ("DehazeFormer-T", "GPU"),
    "DehazeFormer-S": ("DehazeFormer-S", "GPU"),
    "DehazeFormer-B": ("DehazeFormer-B", "GPU"),
}


# --------------------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------------------

def make_table(metrics_csv: Path) -> str:
    """Markdown table of all methods from metrics.csv (means over the 500 images).

    Rounding: PSNR and CIEDE2000 to 2 decimals, SSIM to 3, runtime to whole ms — finer digits
    are below what the metrics can distinguish between methods and would only add noise.
    Runtime is labelled CPU/GPU because the classical methods run in NumPy on the CPU and
    DehazeFormer on the GPU: the numbers are not a like-for-like speed comparison.
    The best value of each metric (dehazing methods only) is printed in bold.
    """
    m = pd.read_csv(metrics_csv).set_index("method")
    missing = [k for k in TABLE_ROWS if k not in m.index]
    if missing:
        raise SystemExit(f"metrics.csv has no row for {missing}: run evaluate.py for them first")

    methods = [k for k in TABLE_ROWS if k != "Hazy input"]
    best = {"psnr": m.loc[methods, "psnr"].max(), "ssim": m.loc[methods, "ssim"].max(),
            "ciede2000": m.loc[methods, "ciede2000"].min()}

    def cell(key, col, fmt):
        v = m.loc[key, col]
        s = format(v, fmt)
        return f"**{s}**" if key != "Hazy input" and col in best and np.isclose(v, best[col]) else s

    n = int(m.loc["DCP", "n_images"])
    lines = [
        f"SOTS-indoor, {n} images. PSNR / SSIM: higher is better; CIEDE2000: lower is better.",
        "",
        "| Method | PSNR (dB) ↑ | SSIM ↑ | CIEDE2000 ↓ | Runtime (ms/image) |",
        "|---|---|---|---|---|",
    ]
    for key, (label, device) in TABLE_ROWS.items():
        rt = m.loc[key, "runtime_ms"]
        rt_s = "—" if pd.isna(rt) else f"{rt:.0f} ({device})"
        lines.append(f"| {label} | {cell(key, 'psnr', '.2f')} | {cell(key, 'ssim', '.3f')} | "
                     f"{cell(key, 'ciede2000', '.2f')} | {rt_s} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Choosing the example images
# --------------------------------------------------------------------------------------

def per_image(stem: str) -> pd.DataFrame:
    """Per-image scores of one method, indexed by file name (e.g. '1416_1.png')."""
    return pd.read_csv(RES / "per_image" / f"{stem}.csv").set_index("filename")


def choose_images() -> list[tuple[str, str]]:
    """Apply the selection rule in the module docstring. Returns [(file name, reason)].

    Each pick skips scenes already used, so the four images show four different rooms
    (the 10 hazy versions of one scene share the same content).
    """
    dcp = per_image("DCP").sort_values("psnr")
    hazy = per_image("Hazy_input").sort_values("psnr")
    used, picks = set(), []

    def take(candidates: pd.DataFrame, reason: str):
        for name, row in candidates.iterrows():
            if row["scene"] not in used:
                used.add(row["scene"])
                picks.append((name, reason))
                return
    take(dcp.iloc[::-1], "DCP's best image")
    # Median: start at the middle row and take the nearest image of an unused scene.
    mid = len(dcp) // 2
    order = sorted(range(len(dcp)), key=lambda i: abs(i - mid))
    take(dcp.iloc[order], "DCP's median image")
    take(hazy, "densest haze")
    take(dcp, "DCP failure case")
    return picks


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

def draw_row(axes, name: str, scores: dict[str, pd.DataFrame], label: str | None) -> None:
    """One image across all columns; under each panel its PSNR / SSIM against the GT."""
    for ax, (title, folder, stem) in zip(axes, COLUMNS):
        ax.imshow(read_rgb(folder / name))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=11)
        if stem is not None:
            r = scores[stem].loc[name]
            ax.set_xlabel(f"{r['psnr']:.2f} dB / {r['ssim']:.3f}", fontsize=10)
        else:
            ax.set_xlabel("PSNR / SSIM", fontsize=10, color="0.5")
    if label:
        axes[0].set_ylabel(label, fontsize=10)


def comparison_figures(picks, out_dir: Path) -> list[Path]:
    """One figure per image plus one with all rows. Images are read from disk as saved,
    i.e. exactly the 8-bit files that evaluate.py scored."""
    scores = {stem: per_image(stem) for _, _, stem in COLUMNS if stem}
    written = []
    ncol = len(COLUMNS)
    for name, reason in picks:
        fig, axes = plt.subplots(1, ncol, figsize=(2.6 * ncol, 2.6), layout="constrained")
        draw_row(axes, name, scores, f"{Path(name).stem}\n{reason}")
        p = out_dir / f"compare_{Path(name).stem}.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        written.append(p)

    fig, axes = plt.subplots(len(picks), ncol, figsize=(2.6 * ncol, 2.3 * len(picks)),
                             layout="constrained", squeeze=False)
    for row, (name, reason) in zip(axes, picks):
        draw_row(row, name, scores, f"{Path(name).stem}\n{reason}")
    p = out_dir / "compare_all.png"
    fig.savefig(p, dpi=120)               # overview for the README: lower dpi keeps it ~2.5 MB
    plt.close(fig)
    written.append(p)
    return written


def failure_figure(name: str, out_dir: Path) -> Path:
    """Why DCP fails on this image, panel by panel (STUDY.md §5).

    Top row: hazy input, DCP output, ground truth.
    Bottom row: dark channel of the *ground truth* (the prior says this should be ~0; on the
    white table and wall it is not), dark channel of the hazy input (what DCP reads as haze
    thickness), refined transmission t (too low on the bright surfaces, so (I - A)/t
    over-amplifies them). Dark channels and t share the colour scale [0, 1].
    DCP is re-run here with the same default parameters as run_classical.py, to get the
    intermediates; its output is identical to the saved one up to 8-bit rounding.
    """
    hazy = read_rgb(DATA / "hazy" / name)
    gt = read_rgb(DATA / "GT" / name)
    res = dcp_dehaze_full(hazy)
    dark_gt = dark_channel(gt)

    fig, ax = plt.subplots(2, 3, figsize=(11, 6.2), layout="constrained")
    panels = [
        (hazy, "Hazy input"), (res.J, "DCP output"), (gt, "Ground truth"),
        (dark_gt, f"Dark channel of ground truth (mean {dark_gt.mean():.2f})"),
        (res.dark, "Dark channel of hazy input"),
        (res.t, f"Refined transmission t (A = [{', '.join(f'{a:.2f}' for a in res.A)}])"),
    ]
    for a, (img, title) in zip(ax.flat, panels):
        im = a.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1)
        a.set_title(title, fontsize=10)
        a.set_xticks([]), a.set_yticks([])
    fig.colorbar(im, ax=ax[1, :], shrink=0.8, label="value (0 to 1)")
    fig.suptitle(f"DCP failure case: {Path(name).stem} (bright, colourless surfaces break the prior)",
                 fontsize=12)
    p = out_dir / f"dcp_failure_{Path(name).stem}.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", nargs="+", help="override the selection rule, e.g. 1416_1 1400_3")
    ap.add_argument("--failure", default=None,
                    help="image for the DCP failure figure (default: DCP's worst image)")
    args = ap.parse_args()
    # The Windows console defaults to cp1252, which has no arrow characters (↑ ↓) or "—".
    sys.stdout.reconfigure(encoding="utf-8")

    table = make_table(RES / "metrics.csv")
    (RES / "results_table.md").write_text(table, encoding="utf-8")
    print(table)

    if args.images:
        picks = [(f"{s}.png" if not s.endswith(".png") else s, "") for s in args.images]
    else:
        picks = choose_images()
    failure = args.failure or per_image("DCP")["psnr"].idxmin()
    failure = failure if failure.endswith(".png") else f"{failure}.png"

    out_dir = RES / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("example images:", ", ".join(f"{n} ({r})" if r else n for n, r in picks))
    for p in comparison_figures(picks, out_dir) + [failure_figure(failure, out_dir)]:
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
