# Paper and code

How this repository maps onto the paper ([arXiv:2610.17951](https://arxiv.org/abs/2610.17951)),
and every choice the code makes where the paper does not say. The spring-2026 notebooks that
came before this code are described in [`legacy/README.md`](../legacy/README.md).

## 1. Where each part of the paper is

| Paper | Code |
|---|---|
| Fig. 1, Algorithm 1, Eqs. 1-4 | `src/models/fetalfusion.py` |
| Resolution-aware scanning, Eq. 2, schedule D = (4, 4, 1, 1) | `SSMBlock`, `FETALFusion(schedule=...)` |
| CDFR, Eq. 3; label-free inference | `CDFRBottleneck` (gates averaged when no domain is given) |
| DPAF, Eq. 4 | `DPAF`, `DecoderStage` |
| Loss, Eq. 5 | `src/losses.py` |
| Datasets, outline filling, split (III-A) | `src/data/prepare.py`, `src/data/splits.py` |
| Training protocol (III-A) | `src/engine.py`, `configs/train.yaml` |
| Metrics (III-A) | `src/metrics.py` |
| Wilcoxon, Holm, bootstrap, ICC(2,1), Bland-Altman | `src/stats.py` |
| Table I and the comparisons of III-B | `main.py table1`, `main.py compare` |
| Label-free against true-label routing (III-C) | `main.py evaluate --oracle` |
| Gate similarity (II-B) | `main.py gates` |
| Run-to-run variation (III-D), Tables II and III | `main.py ablation` |
| Cost columns of Tables I and III | `main.py profile --timing` |
| Where the errors are (III-G) | `main.py errors` |
| HC agreement (III-H) | `main.py hc` |
| Fig. 2 | `main.py figures` |
| The nine comparison models of Table I | `src/models/baselines.py` |

## 2. Model sizes

Counted by `python main.py profile` (millions of parameters):

| Model | This code | Table I |
|---|---|---|
| U-Net | 31.04 | 31.0 |
| Att. U-Net | 31.39 | 31.4 |
| ResU-Net (nnU-Net-style) | 5.87 | 5.9 |
| ResNet-34 U-Net | 24.43 | 24.4 |
| UNet++ (ResNet-34) | 26.07 | 26.1 |
| TransUNet-lite | 18.72 | 18.8 |
| VM-UNet | 29.06 | 30.0 |
| U-Mamba | 7.28 | 7.3 |
| FETALFusion | 16.84 | 16.8 |

| Schedule | State-space parameters | Table III |
|---|---|---|
| 1-1-1-1 | 2.44 | 2.44 |
| 4-1-1-1 | 2.67 | 2.67 |
| 4-4-1-1 | 3.20 | 3.20 |
| 4-4-4-4 | 9.20 | 9.20 |

FETALFusion and its variants follow the training notebook layer for layer. U-Net, Att. U-Net,
ResU-Net, both ResNet-34 models and U-Mamba match Table I to the reported precision.
TransUNet-lite and VM-UNet are rebuilt from the paper's description (a CNN encoder with a
3-layer transformer at 16^2; a 4 x 4 patch embedding with four-directional selective-scan
blocks) and come within 0.1 and 1.0 M of it.

## 3. Choices where the paper does not say

These follow the training notebook unless stated otherwise.

1. **"w/o SSM branch"** removes every state-space block, in the encoder and the decoder
   (13.64 M parameters). This fits the training times in Section III-E (58 against 172 minutes).
2. **Checkpoint selection**: mean per-image Dice on the validation split at 256 x 256, through
   the label-free path. The paper says the validation split and the label-free path are used,
   not which score.
3. **Surface distances**: a mask's surface is the mask minus its binary erosion. HD95 is the
   95th percentile of both directed distance sets pooled together; ASD is the mean of the
   two directed mean distances; NSD is the share of surface pixels of both masks within
   1.5 mm of the other surface. An empty prediction gets no HD95, ASD or NSD (Table I's
   ">10 mm" column counts images, so check `n_missing` in the output).
4. **Resampling**: the predicted probability map is resized (bilinear) to the image's native
   size and thresholded at 0.5 there.
5. **HC**: `cv2.fitEllipse` on the outer contour of the largest predicted region, Ramanujan's
   perimeter, times the image's spacing.
6. **Outline filling**: an outline that does not close is dilated one step at a time (up to 5);
   one that still does not close (an ellipse cut by the image edge) is filled by fitting an
   ellipse. `prepare` prints how many needed each.
7. **Split**: per dataset, a seed-42 permutation of the sorted image names; the first
   round(0.7 n) are training, the next round(0.1 n) validation, the rest test, which gives
   the paper's counts. `prepare` also prints the pixel-spacing range of the HC-18 test images;
   for the split in the paper it was 0.055 to 0.308 mm/px (mean 0.143).
8. **Augmentation probabilities**: flips 0.5 each; rotation always; elastic 0.4; brightness
   0.6 and contrast 0.6 (factors 0.7 to 1.3); sharpness 0.3 (0.5 to 2.0); blur 0.6 (kernel 3 or 5).
9. **Initialisation**: FETALFusion uses the notebook's (Kaiming-normal convolutions,
   N(0, 0.01) linear layers, which also resets the linear layers inside each Mamba).
   Baselines use PyTorch defaults.
10. **Baselines without auxiliary heads** are trained on L_seg alone. The training notebook
    added the same segmentation loss again with weights 0.4 and 0.2 for them (1.6 L_seg); with
    AdamW this only changes how gradient clipping acts.
11. **Second run of the full model**: same settings and seed (`--name fetalfusion_run2`); the
    paper attributes the difference between runs to non-deterministic GPU kernels and
    data-loader order. Use `--seed 1` for a seed-controlled second run instead.
12. **Ablation statistics**: each variant is tested against each full-model run, Holm-corrected
    across all variants passed to `ablation` (the paper's seven: four of Table II and three
    schedules of Table III). The per-domain table uses Holm over the 2 domains x 3 metrics.
13. **Latency**: mean over 50 forward passes of one 256 x 256 image after 10 warm-up passes.
    **Peak memory**: largest CUDA allocation over three training steps at batch 8.
    The 128^2 share of forward time reported by `profile --timing` covers the two state-space
    blocks at 128^2 (encoder and decoder stage 1).

## 4. The Mamba layer

On a CUDA machine with `mamba-ssm` installed, every Mamba layer is the official
`mamba_ssm.Mamba`. Everywhere else it is `MambaTorch` (`src/models/mamba.py`): the same
parameters with the same names and shapes, so checkpoints load either way, and the same
selective scan (tested against the step-by-step recurrence in `tests/test_mamba.py`). On a
CPU the scan runs step by step; on a GPU without `mamba-ssm` it runs in chunks of 32 steps,
each computed in parallel and checkpointed during training. It is slower than the fused
kernel, and its results can differ from it at floating-point level. Force a backend with
`FETALFUSION_SSM=torch` or `FETALFUSION_SSM=mamba_ssm`.
