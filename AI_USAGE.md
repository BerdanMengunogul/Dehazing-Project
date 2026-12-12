# AI Usage Log

Source material for the report's **Statement of AI Usage**. One entry per work session:
what was produced, with which tool, and what I (Berdan) checked or changed myself.

Tool: **Claude Code** (Anthropic), model Claude Opus 5.5, in VS Code.

| Date | Step | What the AI tool produced | My own verification / changes |
|---|---|---|---|
| 2026-12-12 | Phase 1, step 1 (setup) | `requirements.txt`, `.gitignore`, `README.md` skeleton, `AI_USAGE.md`, `STUDY.md` skeleton, `src/check_setup.py`; created the Python 3.11 environment; moved the dataset to the layout DehazeFormer expects and removed `data/` from git tracking and history. Download links taken from the official DehazeFormer README. Copied the official DehazeFormer repo (unmodified, commit `5af7c34`) into `third_party/` and wrote `third_party/README.md`. | Downloaded the dataset and the indoor weights myself. _rest to fill in_ |
| 2026-12-12 | Phase 1, step 2 (evaluation) | `src/io_utils.py` (image I/O), `src/evaluate.py` (PSNR own code; SSIM and CIEDE2000 via scikit-image; runtime merged from `runtime.csv`; per-image and summary CSVs; parallel processes); STUDY.md section 7; first table row (hazy input). Checked PSNR against scikit-image, SSIM against pytorch_msssim, CIEDE2000 against Sharma et al.'s test data, parallel vs. serial output. | _to fill in_ |
| 2026-12-12 | Phase 1, step 4 (DehazeFormer) | Ran the official `test.py` unmodified for -T/-S/-B; `src/time_dehazeformer.py` (own timing script, imports the third-party model); profiled the slow runtime; README run instructions + results table; STUDY.md section 6 (checked against the vendored model code). Paper table values were read via a summarised fetch of arXiv v1 and still need checking against the PDF. | _to fill in_ |

## Notes for the statement

- Third-party code (DehazeFormer, MIT license) is in `third_party/` and was **not** written by AI or by me.
- All references were checked against the publisher's pages / the original papers: _to confirm before submission_.
- Library functions used for evaluation (scikit-image SSIM, CIEDE2000) are cited as libraries, not presented as own work.
