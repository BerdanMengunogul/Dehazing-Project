# Single-Image Dehazing: Classical Priors vs. DehazeFormer

CEN 415 Image Processing — course project (and start of graduation project).

Compares hand-crafted dehazing methods, **implemented from scratch in this repo**, with the
transformer-based **DehazeFormer** (Song et al., IEEE TIP 2023), which is run unmodified from the
authors' official code.

| Method | Type | Where | Status |
|---|---|---|---|
| Histogram equalization (HE) | contrast enhancement baseline | `src/` (own code) | Phase 1 – todo |
| CLAHE | contrast enhancement baseline | `src/clahe.py` (own code) | Phase 1 – todo |
| Dark Channel Prior + guided filter | physical prior | `src/dcp.py`, `src/guided_filter.py` (own code) | Phase 1 – todo |
| DehazeFormer (indoor weights) | learned (vision transformer) | `third_party/DehazeFormer/` (**third-party, MIT**) | Phase 1 – todo |
| Color Attenuation Prior | physical prior | `src/` (own code) | Phase 2 – todo |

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

_To be filled in as each phase is completed._

1. Classical methods on SOTS-indoor: _todo_
2. DehazeFormer on SOTS-indoor: _todo_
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
4. Figures and table: _todo_
5. Demo (Gradio): _todo_

## 5. Repository structure

```
src/                 own code: methods, evaluation, figures, demo
third_party/         unmodified third-party code (DehazeFormer, MIT license)
data/                datasets (not in git)
results/             outputs; CSV tables are tracked, images are not
STUDY.md             study notes: theory, methods, metrics, likely Q&A
AI_USAGE.md          log of AI-tool usage (for the report's Statement of AI Usage)
```

## 6. Results

SOTS-indoor, 500 images. PSNR / SSIM higher is better, CIEDE2000 lower is better.

| Method | PSNR (dB) | SSIM | CIEDE2000 | Runtime (ms/image) |
|---|---|---|---|---|
| Hazy input (no dehazing) | 11.97 | 0.695 | 20.32 | — |

_Other methods are added as they are implemented._

## References

1. Y. Song, Z. He, H. Qian, X. Du, "Vision Transformers for Single Image Dehazing," *IEEE Transactions on Image Processing*, vol. 32, pp. 1927–1941, 2023. Code: https://github.com/IDKiro/DehazeFormer
2. K. He, J. Sun, X. Tang, "Single Image Haze Removal Using Dark Channel Prior," *IEEE TPAMI*, vol. 33, no. 12, pp. 2341–2353, 2011 (conference version: CVPR 2009).
3. K. He, J. Sun, X. Tang, "Guided Image Filtering," *IEEE TPAMI*, vol. 35, no. 6, pp. 1397–1409, 2013 (conference version: ECCV 2010).
4. K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*, Academic Press, 1994, pp. 474–485.
5. Q. Zhu, J. Mai, L. Shao, "A Fast Single Image Haze Removal Algorithm Using Color Attenuation Prior," *IEEE TIP*, vol. 24, no. 11, pp. 3522–3533, 2015.
6. B. Li, W. Ren, D. Fu, D. Tao, D. Feng, W. Zeng, Z. Wang, "Benchmarking Single-Image Dehazing and Beyond," *IEEE TIP*, vol. 28, no. 1, pp. 492–505, 2019. (RESIDE)
7. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity," *IEEE TIP*, vol. 13, no. 4, pp. 600–612, 2004. (SSIM)
8. G. Sharma, W. Wu, E. N. Dalal, "The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations," *Color Research & Application*, vol. 30, no. 1, pp. 21–30, 2005.
