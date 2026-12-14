# Single-Image Dehazing: Classical Priors vs. DehazeFormer

CEN 415 Image Processing — Course Project

Compares hand-crafted dehazing methods, **implemented from scratch in this repo**, with the
transformer-based **DehazeFormer** (Song et al., IEEE TIP 2023), which is run unmodified from the
authors' official code.

| Method | Type | Where | Status |
|---|---|---|---|
| Histogram equalization (HE) | contrast enhancement baseline | `src/histeq.py` (own code) | Phase 1 – done |
| CLAHE | contrast enhancement baseline | `src/clahe.py` (own code) | Phase 1 – done |
| Dark Channel Prior + guided filter | physical prior | `src/dcp.py`, `src/guided_filter.py` (own code) | Phase 1 – done |
| DehazeFormer (indoor weights) | learned (vision transformer) | `third_party/DehazeFormer/` (**third-party, MIT**) | Phase 1 – done |
| Color Attenuation Prior + guided filter | physical prior (3 learned coefficients) | `src/cap.py` (own code) | Phase 2 – done |

> **Third-party code policy.** Everything outside `third_party/` was written for this project.
> Code in `third_party/` is used as-is and clearly marked as third-party. The comparison,
> evaluation, figures and analysis in `src/` are original. See [AI_USAGE.md](AI_USAGE.md) for
> how AI tools were used.

---

## 1. Setup (Windows, NVIDIA GPU)

Tested: Windows 11, RTX 4050 Laptop GPU (6 GB), NVIDIA driver 580, Python 3.11, PyTorch 2.7.1 + CUDA 12.6.

Python 3.11 is recommended (Python 3.13 also has PyTorch wheels, but some packages lag behind).
Put the virtual environment **outside OneDrive / cloud-synced folders**: it is ~5 GB.

Using [uv](https://docs.astral.sh/uv/) (installs Python 3.11 for you):

```powershell
uv venv C:\Users\<you>\venvs\dehaze --python 3.11
uv pip install --python C:\Users\<you>\venvs\dehaze\Scripts\python.exe -r requirements.txt
C:\Users\<you>\venvs\dehaze\Scripts\Activate.ps1
```

Or with plain pip, if Python 3.11 is already installed:

```powershell
py -3.11 -m venv C:\Users\<you>\venvs\dehaze
C:\Users\<you>\venvs\dehaze\Scripts\Activate.ps1
pip install -r requirements.txt
```

Check everything (GPU, packages, dataset layout, weights):

```powershell
python src/check_setup.py
```

## 2. Data: RESIDE SOTS-indoor (test set, 500 pairs)

SOTS (Synthetic Objective Testing Set) is the test split of RESIDE (Li et al., 2019):
50 indoor clear scenes (from NYU Depth v2), each rendered with 10 haze settings, i.e. 500 hazy images (620×460).

**Recommended source: the DehazeFormer authors' rearranged copy.** It already has the folder
layout their `test.py` expects, with the ground truth duplicated so every hazy image has a GT
file of the same name:

- Google Drive: https://drive.google.com/drive/folders/1Yy_GH6_bydYPU6_JJzFQwig4LTh86VI4?usp=sharing
- BaiduPan: https://pan.baidu.com/s/1WVdNccqDMnJ5k5Q__Y2dsg?pwd=gtuw (code `gtuw`)

(Links from the "Download" section of https://github.com/IDKiro/DehazeFormer.) In the `data`
folder there, download only the **RESIDE-IN `test`** part (not `train`) and place it so that:

```
data/
└── RESIDE-IN/
    └── test/
        ├── GT/     1400_1.png … 1449_10.png   (500 files; GT repeated 10× per scene)
        └── hazy/   1400_1.png … 1449_10.png   (500 files)
```

If you unzip and get `data/RESIDE-IN/test/test/...`, move `GT/` and `hazy/` up one level.

Original source: RESIDE project page, https://sites.google.com/view/reside-dehaze-datasets
(SOTS → indoor). The original files name GT `1400.png` and hazy `1400_1.png`; the
authors' copy above just renames and duplicates GT, so the images are the same.

## 3. DehazeFormer pretrained weights (indoor)

From the same Google Drive / BaiduPan folder above, open `saved_models/indoor/` and download
the `.pth` files. **At least `dehazeformer-b.pth`** (the main model used here); `-t` and `-s`
are worth adding for the runtime comparison. Place them at:

```
third_party/DehazeFormer/saved_models/indoor/dehazeformer-b.pth
third_party/DehazeFormer/saved_models/indoor/dehazeformer-s.pth   (optional)
third_party/DehazeFormer/saved_models/indoor/dehazeformer-t.pth   (optional)
```

(The official README draws this folder as `save_models`, but `test.py` defaults to
`--save_dir ./saved_models/`, so use `saved_models`.)

Weights and data are ignored by git and are never committed.

## 4. Running

### Quick start: one command

`run_all.ps1` (own code) runs every step below in order with the venv's Python. You don't
need to activate the environment first.

```powershell
.\run_all.ps1          # everything: check → classical → DehazeFormer → evaluate → results
.\run_all.ps1 demo     # only the Gradio demo
```

You can also run one step at a time: `.\run_all.ps1 check | classical | dehazeformer | evaluate | results | demo`.
Options: `-Venv <folder>` if the environment is not at `%USERPROFILE%\venvs\dehaze`, and
`-Models b` to run only DehazeFormer-B instead of B, S and T. The script stops at the first
failing command. The only exception is the expected crash at the end of `test.py` (see step 2),
which it checks by counting the 500 output images. If Windows says running scripts is
disabled, use `powershell -ExecutionPolicy Bypass -File .\run_all.ps1`.

### Step by step

1. Classical methods on SOTS-indoor (own code, CPU):

   ```powershell
   python src/verify_classical.py                 # checks vs. OpenCV and brute-force references (~6 s)
   python src/run_classical.py --method all       # he, clahe, dcp, dcp-coarse, cap, cap-coarse (~8 min)
   python src/evaluate.py --pred results/sots_indoor/he --method HE
   python src/evaluate.py --pred results/sots_indoor/clahe --method CLAHE
   python src/evaluate.py --pred results/sots_indoor/dcp --method DCP
   python src/evaluate.py --pred results/sots_indoor/dcp-coarse --method "DCP (no refinement)"
   python src/evaluate.py --pred results/sots_indoor/cap --method CAP
   python src/evaluate.py --pred results/sots_indoor/cap-coarse --method "CAP (no refinement)"
   ```

   `run_classical.py` writes the outputs to `results/sots_indoor/<method>/` with a
   `runtime.csv` (method call only, array in → array out, no file I/O). Parameters are the
   papers' defaults, fixed in advance and not tuned on SOTS: HE and CLAHE on the luminance Y
   (CLAHE: 8×8 tiles, clip limit 2.0); DCP: 15×15 patch, ω = 0.95, t0 = 0.1, top 0.1 % for A,
   guided filter with colour guide, r = 60, ε = 10⁻⁴. CAP: θ₀ = 0.121779, θ₁ = 0.959710,
   θ₂ = −0.780245, 15×15 minimum filter, β = 1.0, top 0.1 % for A, t limited to [0.1, 0.9]
   (all from the paper); the paper gives no guided-filter parameters, so CAP uses DCP's.
   `dcp-coarse` and `cap-coarse` skip the guided filter (ablation).
2. DehazeFormer on SOTS-indoor, official `test.py` unmodified, then timing, for each of `b`, `s`, `t`:

   ```powershell
   cd third_party/DehazeFormer
   python test.py --model dehazeformer-b --dataset RESIDE-IN --exp indoor --data_dir ../../data/ --result_dir ../../results/dehazeformer_official/ --num_workers 4
   cd ../..
   python src/time_dehazeformer.py --model dehazeformer-b
   python src/evaluate.py --pred results/dehazeformer_official/RESIDE-IN/dehazeformer-b/imgs --method DehazeFormer-B
   ```

   `test.py` writes the 500 outputs and its own per-image `results.csv`, then **crashes on its
   very last line on Windows**: it renames the CSV to a name containing `|` (e.g.
   `37.84 | 0.9936.csv`), which Windows does not allow. Everything has been written by then,
   so the crash is harmless; the code is left unmodified on purpose.
   `src/time_dehazeformer.py` (own code) imports the third-party model and times inference
   only, writing `runtime.csv` next to the outputs (the official code has no timing).
3. Evaluation (PSNR / SSIM / CIEDE2000 / runtime → CSV), one call per method:

   ```powershell
   python src/evaluate.py --pred <folder with the method's outputs> --method "<name>"
   # e.g. the "no dehazing" baseline: score the hazy inputs themselves
   python src/evaluate.py --pred data/RESIDE-IN/test/hazy --method "Hazy input"
   ```

   Outputs are matched to `data/RESIDE-IN/test/GT/` by file name. Writes
   `results/per_image/<method>.csv` (one row per image, with scene and haze setting) and
   adds/replaces the method's row in `results/metrics.csv` (means). Runtime is read from a
   `runtime.csv` (`filename,ms`) in the output folder, written by the script that ran the
   method; without it the runtime column stays empty. Uses all CPU cores (`--workers N` to
   limit); ~2 min for the 500 SOTS images.
4. Results table and figures (after steps 1–3 for every method):

   ```powershell
   python src/make_results.py
   ```

   Reads only `results/metrics.csv`, `results/per_image/*.csv` and the saved output images
   (nothing is re-scored). Writes `results/results_table.md` and `results/figures/`: one
   side-by-side figure per example image, an overview `compare_all.png`, and
   `dcp_failure_<image>.png` (dark channels and transmission of the failure case, DCP re-run
   with the same parameters to get the intermediates). The example images are chosen by a
   fixed rule on the per-image scores, not by hand: DCP's best, DCP's median, the densest
   haze (lowest hazy-input PSNR) and DCP's worst image, each from a different scene.
   `--images 1416_1 1400_3` overrides the choice.
5. Demo (Gradio):

   ```
   python src/demo.py            # http://127.0.0.1:7860   (--share for a temporary public link)
   ```

   Upload a hazy image (or click one of the four SOTS examples from the figures below). It
   runs HE, CLAHE, DCP, CAP and DehazeFormer (T/S/B, indoor weights) with the same functions and
   parameters as the results, and shows the outputs side by side with each method's runtime.
   Runtimes are timed over the same span as in the batch scripts (array in, array out, after
   one untimed warm-up pass). They are single runs, so they vary more than the 500-image means
   in the table. Images larger than the "max side" slider (default 1024 px) are shrunk first.
   Needs a CUDA GPU.

## 5. Repository structure

```
run_all.ps1          own code: runs the whole pipeline (or one step) with one command
src/                 own code: methods, evaluation, figures, demo
third_party/         unmodified third-party code (DehazeFormer, MIT license)
data/                datasets (not in git)
results/             outputs; CSV tables are tracked, images are not
STUDY.md             study notes: theory, methods, metrics, likely Q&A
AI_USAGE.md          log of AI-tool usage (for the report's Statement of AI Usage)
```

## 6. Results

Generated by `src/make_results.py` (`results/results_table.md`). SOTS-indoor, 500 images. PSNR / SSIM: higher is better; CIEDE2000: lower is better.

| Method | PSNR (dB) ↑ | SSIM ↑ | CIEDE2000 ↓ | Runtime (ms/image) |
|---|---|---|---|---|
| Hazy input (no dehazing) | 11.97 | 0.695 | 20.32 | — |
| HE (luminance) | 15.08 | 0.757 | 13.79 | 27 (CPU) |
| CLAHE (luminance) | 12.98 | 0.721 | 17.78 | 42 (CPU) |
| DCP without refinement | 17.94 | 0.789 | 8.52 | 73 (CPU) |
| DCP + own guided filter | 19.80 | 0.853 | 7.48 | 448 (CPU) |
| CAP without guided filter | 20.35 | 0.834 | 6.95 | 88 (CPU) |
| CAP + own guided filter | 21.17 | 0.860 | 6.23 | 451 (CPU) |
| DehazeFormer-T | 35.13 | 0.987 | 1.16 | 96 (GPU) |
| DehazeFormer-S | 36.76 | 0.990 | 0.99 | 206 (GPU) |
| DehazeFormer-B | **37.81** | **0.991** | **0.89** | 425 (GPU) |

All numbers from `src/evaluate.py` (full-resolution SSIM, on the saved 8-bit outputs).
GPU: RTX 4050 Laptop (6 GB), FP32, batch 1, 620×460 input, including the copy to and from the GPU.
CPU (classical methods): Intel Core i7-12700H, NumPy, one image at a time. Most of DCP's and
CAP's time is the colour-guide guided filter (~274 ms in a profile of one image; a grey guide
takes ~80 ms).

**Runtimes vary with machine load.** CPU means are skewed upwards by slow outliers: DCP and CAP
were re-timed back to back in one run (the rows above); medians there were DCP 358 ms / CAP
353 ms, and 59 / 92 ms without the guided filter. In an earlier run DCP's mean was 332 ms. On the
same 20 images timed alternately, DCP and CAP take the same time (345 vs. 339 ms). Read the
column as "tens of ms" vs. "hundreds of ms", not to the last digit.

**Check against the paper.** The official `test.py` gives the following (paper values are from
Table IV of the arXiv version, *to be confirmed against the published PDF*):

| Model | official `test.py` PSNR / SSIM | paper PSNR / SSIM |
|---|---|---|
| DehazeFormer-T | 35.15 / 0.9893 | 35.15 / 0.989 |
| DehazeFormer-S | 36.79 / 0.9918 | 36.82 / 0.992 |
| DehazeFormer-B | 37.84 / 0.9936 | 37.84 / 0.994 |

T and B are reproduced exactly; S is 0.03 dB lower (the official README notes that small
differences come from the image codec of the installed OpenCV build). Our own table is
slightly lower than `test.py` because we score the saved 8-bit PNGs (`test.py` scores the
float output before saving: −0.01 to −0.04 dB) and compute SSIM at full resolution
(`test.py` downsamples to ~256 px first: about −0.002).

### Example images

Hazy input, the four classical methods, DehazeFormer-B and the ground truth; under each panel
PSNR / SSIM of that image. Rows chosen by the rule in step 4 of "Running" above.

![Side-by-side comparison](results/figures/compare_all.png)

- **1403_1 (DCP's best, 26.1 dB):** the prior holds (dark wood, shadows), DCP removes most of
  the haze; HE makes this image *worse* than the input (10.5 dB vs. 13.4 dB).
- **1405_8 (DCP's median, 20.0 dB):** DCP clears the haze but over-saturates (orange floor
  and wall).
- **1429_10 (densest haze, input 6.6 dB):** HE and CLAHE only stretch contrast, the haze stays;
  DCP recovers most of the scene but darker than the GT; DehazeFormer-B 38.1 dB.
- **1416_1 (DCP failure, 11.0 dB, below the 18.6 dB input):** the white table and wall break
  the prior. All 10 hazy versions of scene 1416 are DCP's 10 worst images. CAP keeps the table
  white (17.2 dB).
- **CAP vs. DCP:** CAP is better on 1405_8 and 1416_1, worse on 1403_1 and on the densest haze
  (1429_10: 13.1 vs. 19.7 dB, visible haze left), see below.

![DCP failure case](results/figures/dcp_failure_1416_1.png)

Why it fails (STUDY.md §5): the ground truth's own dark channel is bright on the table and wall
(mean 0.40, the highest of all 50 scenes), so DCP reads the white surface as thick haze, the
transmission drops to ~0.1–0.2 there, and `(I − A)/t` pushes the table to a dark purple-grey.

### Color Attenuation Prior vs. Dark Channel Prior

CAP is better than DCP on all three metrics and on 347 of the 500 images (+1.37 dB on
average); it falls below the hazy input on 4 images (DCP: 23). Scene 1416, DCP's failure, is
CAP's biggest gain (17.5 vs. 11.1 dB averaged over its 10 versions): its 15×15 minimum filter
takes the depth of the white table from coloured neighbours.

DCP stays better in dense haze. Images split into quarters by the hazy input's PSNR (mean PSNR, dB):

| Haze | densest | 2 | 3 | lightest |
|---|---|---|---|---|
| DCP | **20.31** | 20.20 | 19.86 | 18.81 |
| CAP | 18.44 | **21.61** | **22.50** | **22.12** |

The reason follows from CAP's coefficients: depth is largest for a white pixel,
d = θ₀ + θ₁ ≈ 1.08, so with β = 1 the transmission is never below e^−1.08 ≈ 0.34. CAP therefore never treats
more than ~⅔ of a pixel as haze (≤ 3× amplification), while DCP allows up to 90 % (t₀ = 0.1). STUDY.md §8.

## References

1. Y. Song, Z. He, H. Qian, X. Du, "Vision Transformers for Single Image Dehazing," *IEEE Transactions on Image Processing*, vol. 32, pp. 1927–1941, 2023. Code: https://github.com/IDKiro/DehazeFormer
2. K. He, J. Sun, X. Tang, "Single Image Haze Removal Using Dark Channel Prior," *IEEE TPAMI*, vol. 33, no. 12, pp. 2341–2353, 2011 (conference version: CVPR 2009).
3. K. He, J. Sun, X. Tang, "Guided Image Filtering," *IEEE TPAMI*, vol. 35, no. 6, pp. 1397–1409, 2013 (conference version: ECCV 2010).
4. K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*, Academic Press, 1994, pp. 474–485.
5. Q. Zhu, J. Mai, L. Shao, "A Fast Single Image Haze Removal Algorithm Using Color Attenuation Prior," *IEEE TIP*, vol. 24, no. 11, pp. 3522–3533, Nov. 2015. DOI [10.1109/TIP.2015.2446191](https://doi.org/10.1109/TIP.2015.2446191) (open access; details checked on IEEE Xplore, parameter values read from the paper's text).
6. B. Li, W. Ren, D. Fu, D. Tao, D. Feng, W. Zeng, Z. Wang, "Benchmarking Single-Image Dehazing and Beyond," *IEEE TIP*, vol. 28, no. 1, pp. 492–505, 2019. (RESIDE)
7. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity," *IEEE TIP*, vol. 13, no. 4, pp. 600–612, 2004. (SSIM)
8. G. Sharma, W. Wu, E. N. Dalal, "The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations," *Color Research & Application*, vol. 30, no. 1, pp. 21–30, 2005.
9. R. C. Gonzalez, R. E. Woods, *Digital Image Processing*, Pearson (chapter on intensity transformations: histogram equalization).
