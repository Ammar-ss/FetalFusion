# Spring-2026 notebooks

The Kaggle notebooks this project started from, kept unchanged.

| File | What it is |
|---|---|
| `FETAL FUSION.ipynb` | FETALFusion, U-Net, Attention U-Net, TransUNet, Swin-UNet and nnU-Net-style training on a T4 |
| `v-and-u-mamba.ipynb` | U-Mamba and VM-UNet runs from the same period |

They use an earlier evaluation protocol than the arXiv paper: an 80/20 split with no separate
test split, distance metrics at 256 x 256 on sampled mask pixels, a fixed 0.28 mm/px spacing
for every image, and shorter schedules for the baselines. Their numbers are therefore not
comparable with the paper's; the code in `src/` follows the paper's protocol.

The FETALFusion architecture is the same. `src/models/fetalfusion.py` reproduces it layer for
layer, and weights saved by these notebooks load with `load_checkpoint` in `src/utils.py`
(`MMAF` was renamed `DPAF`; the unused third gate head and the domain classifier are dropped).
