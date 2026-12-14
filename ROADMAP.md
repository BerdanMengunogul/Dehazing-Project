# Roadmap

Build order. A step is ticked only when it runs end-to-end. Each phase is finished before the next one starts.

## Phase 1 — presentation

- [x] **1. Setup**: requirements, .gitignore, README skeleton, environment, dataset layout, DehazeFormer code + indoor weights in `third_party/` (`python src/check_setup.py` passes)
- [x] **2. Evaluation script** (`src/evaluate.py`): PSNR, SSIM, CIEDE2000, runtime (ms/image) over a folder of outputs vs. GT → CSV
- [x] **4. DehazeFormer on SOTS-indoor**: official `test.py`, unmodified, `-b` (+ `-s`, `-t` for runtime); check the score against the paper *(done before step 3: dependency risk)*
- [x] **3. Classical methods from scratch**: histogram equalization, CLAHE, own guided filter, Dark Channel Prior (`python src/verify_classical.py` passes)
- [x] **5. Results** (`python src/make_results.py`): one table (all methods × PSNR / SSIM / CIEDE2000 / runtime); side-by-side figures for ~4 images (hazy / HE / CLAHE / DCP / DehazeFormer / GT), including one DCP failure case (sky / white regions)
- [x] **6. Demo** (`python src/demo.py`): Gradio app, upload a hazy image → all methods side by side with runtimes
- [x] **STUDY.md for Phase 1**: each method, metrics, DehazeFormer vs. priors, why DCP fails on sky, 15 likely questions with answers

## Phase 2 — final code + report

- [x] **7. Color Attenuation Prior**: own implementation, evaluated on SOTS (`python src/run_classical.py --method cap`)
- [ ] **8. RTTS (real haze)**: all methods; no-reference metrics NIQE, BRISQUE (+ FADE if a usable implementation exists, marked third-party)
- [ ] **9. Analysis**: SOTS results by haze density; quality-vs-runtime plot; DCP parameter sensitivity (patch size, ω, t₀, guided filter radius)
- [ ] **10. Final README**: reproduces everything from a fresh clone
- [ ] **STUDY.md and AI_USAGE.md complete**

## Standing rules

- Third-party code only in `third_party/`, clearly marked in comments and README.
- Every citation real and verifiable; no invented references or numbers.
- Every function commented: what it does, the math, why each step.
- `AI_USAGE.md` updated after every step.
