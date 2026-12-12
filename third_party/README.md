# Third-party code — NOT written for this project

Everything in this folder is third-party code, included unmodified so the comparison can be
reproduced. It is **not** part of the original work of this project. The original work (classical
methods, evaluation, figures, analysis, demo) is in `src/`.

## DehazeFormer

| | |
|---|---|
| Paper | Y. Song, Z. He, H. Qian, X. Du, "Vision Transformers for Single Image Dehazing," *IEEE TIP*, vol. 32, pp. 1927–1941, 2023 |
| Source | https://github.com/IDKiro/DehazeFormer |
| Commit | `5af7c34d6f8e0784a88a2132a7add296bf99ca9c` (2024-08-18) |
| License | MIT, see `DehazeFormer/LICENSE` |
| Modifications | none |
| Pretrained weights | indoor (ITS-trained) `dehazeformer-{t,s,b}.pth` from the authors' Google Drive, placed in `DehazeFormer/saved_models/indoor/`; not in git |

Vendored with `git clone` and the `.git` folder removed. To restore it exactly:

```
git clone https://github.com/IDKiro/DehazeFormer.git
git -C DehazeFormer checkout 5af7c34d6f8e0784a88a2132a7add296bf99ca9c
```
