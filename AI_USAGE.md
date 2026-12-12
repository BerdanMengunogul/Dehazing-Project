# AI Usage Log

Source material for the report's **Statement of AI Usage**. One entry per work session:
what was produced, with which tool, and what I (Berdan) checked or changed myself.

Tool: **Claude Code** (Anthropic), model Claude Opus 5.5, in VS Code.

| Date | Step | What the AI tool produced | My own verification / changes |
|---|---|---|---|
| 2026-12-12 | Phase 1, step 1 (setup) | `requirements.txt`, `.gitignore`, `README.md` skeleton, `AI_USAGE.md`, `STUDY.md` skeleton, `src/check_setup.py`; created the Python 3.11 environment; moved the dataset to the layout DehazeFormer expects and removed `data/` from git tracking and history. Download links taken from the official DehazeFormer README. Copied the official DehazeFormer repo (unmodified, commit `5af7c34`) into `third_party/` and wrote `third_party/README.md`. | Downloaded the dataset and the indoor weights myself. _rest to fill in_ |
| 2026-12-12 | Phase 1, step 2 (evaluation) | `src/io_utils.py` (image I/O), `src/evaluate.py` (PSNR own code; SSIM and CIEDE2000 via scikit-image; runtime merged from `runtime.csv`; per-image and summary CSVs; parallel processes); STUDY.md section 7; first table row (hazy input). Checked PSNR against scikit-image, SSIM against pytorch_msssim, CIEDE2000 against Sharma et al.'s test data, parallel vs. serial output. | _to fill in_ |
| 2026-12-12 | Phase 1, step 4 (DehazeFormer) | Ran the official `test.py` unmodified for -T/-S/-B; `src/time_dehazeformer.py` (own timing script, imports the third-party model); profiled the slow runtime; README run instructions + results table; STUDY.md section 6 (checked against the vendored model code). Paper table values were read via a summarised fetch of arXiv v1 and still need checking against the PDF. | _to fill in_ |
| 2026-12-12 | Phase 1, step 3 (classical methods) | `src/histeq.py` (HE on luminance, own YCbCr conversion), `src/clahe.py` (CLAHE: tiles, clip + redistribution, bilinear interpolation), `src/guided_filter.py` (O(N) box filter via cumulative sums, guided filter with grey and colour guide), `src/dcp.py` (dark channel, A, transmission, refinement, recovery), `src/run_classical.py` (runs + times the methods), `src/verify_classical.py` (checks: HE identical to OpenCV `equalizeHist`; CLAHE within 1 grey level of OpenCV `createCLAHE` on 0.035 % of pixels; guided filter and box/min filters equal to brute-force versions to ~1e-15). Ran all four on SOTS-indoor and evaluated; looked at outputs and found the failure case (scene 1416); STUDY.md sections 2–5. Guided-filter parameters r = 60, eps = 1e-4 are recalled from the guided filter paper's dehazing example and still need checking against the PDF. | _to fill in_ |
| 2026-12-12 | Phase 1, step 5 (results) | `src/make_results.py`: results table from `metrics.csv` (`results/results_table.md`, copied into README); side-by-side figures (hazy / HE / CLAHE / DCP / DehazeFormer-B / GT) for 4 images chosen by a fixed rule on the per-image scores (DCP best 1403_1, median 1405_8, densest haze 1429_10, worst 1416_1); DCP failure figure for 1416_1 (GT and hazy dark channels, transmission). README results section and run instructions; `.gitignore` exception for `results/figures/`. Looked at the figures and wrote the per-image observations in the README. | Chose scene 1416 as the failure case. _rest to fill in_ |

## Notes for the statement

- Third-party code (DehazeFormer, MIT license) is in `third_party/` and was **not** written by AI or by me.
- All references were checked against the publisher's pages / the original papers: _to confirm before submission_.
- Library functions used for evaluation (scikit-image SSIM, CIEDE2000) are cited as libraries, not presented as own work.
