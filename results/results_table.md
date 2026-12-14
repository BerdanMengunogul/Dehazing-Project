SOTS-indoor, 500 images. PSNR / SSIM: higher is better; CIEDE2000: lower is better.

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
