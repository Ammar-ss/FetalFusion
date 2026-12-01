# FETALFusion

**Resolution-Aware State-Space Modeling for Multi-Domain Fetal Head Segmentation**

Ammar Bhilwarawala and Mainak Bandyopadhyay, School of Computer Engineering, KIIT Deemed to be University, Bhubaneswar

[arXiv:2610.17951](https://arxiv.org/abs/2610.17951)

FETALFusion segments the fetal head in 2D ultrasound from two acquisition types, transabdominal
(HC-18) and transperineal (PSFHS), with one model and no domain label at test time. It is a
U-shaped network whose encoder stages run a residual CNN branch and a Mamba (state-space)
branch side by side. Four-directional scans are used only at the two highest-resolution stages,
bottleneck features pass through one channel gate per acquisition type (CDFR; the gates are
averaged at inference), and a small landmark head acts as an elliptical shape prior.

The paper compares ten methods on a held-out test set of 471 images, every model trained under
the same schedule and scored by surface distances at native resolution, and reads the ablation
against the variation between two training runs of the full model.

![FETALFusion architecture](assets/fig1_architecture.png)

## Results reported in the paper

Held-out test set, 471 images (200 HC-18, 271 PSFHS), mean over images. FETALFusion uses the
averaged gates and no domain label. HD95, ASD in mm; ">10 mm": images with HD95 above 10 mm;
TTA: four-view flip test-time augmentation; latency for one 256 x 256 image on a T4.

**Table I**

| Method | Params (M) | ms/img | DSC | IoU | HD95 | HD95 med. | ASD | NSD | >10 mm | DSC (TTA) | HD95 (TTA) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Net | 31.0 | 40.6 | .9600 | .9272 | 2.32 | 1.51 | 0.78 | .8816 | 9 | .9608 | 2.10 |
| Att. U-Net | 31.4 | 40.8 | .9603 | .9272 | 2.26 | 1.51 | 0.78 | .8804 | 9 | .9610 | 2.15 |
| ResU-Net (nnU-Net-style) | 5.9 | 9.4 | .9557 | .9180 | 2.70 | 1.73 | 0.88 | .8556 | 12 | .9592 | 2.42 |
| ResNet-34 U-Net | 24.4 | 6.4 | .9605 | .9278 | 2.02 | 1.46 | 0.75 | .8850 | 4 | .9626 | 1.88 |
| UNet++ (ResNet-34) | 26.1 | 11.9 | .9640 | .9323 | 1.88 | 1.48 | 0.70 | .8929 | 2 | .9645 | 1.85 |
| TransUNet-lite | 18.8 | 37.0 | .9586 | .9226 | 2.42 | 1.74 | 0.82 | .8649 | 7 | .9602 | 2.23 |
| VM-UNet | 30.0 | 34.5 | .9337 | .8842 | 3.62 | 2.50 | 1.27 | .7609 | 17 | .9373 | 3.09 |
| U-Mamba | 7.3 | 11.8 | .9601 | .9253 | 2.41 | 1.63 | 0.81 | .8721 | 8 | .9631 | 2.07 |
| **FETALFusion** | 16.8 | 36.6 | .9627 | .9301 | 2.10 | 1.52 | 0.75 | .8855 | 4 | .9651 | 1.87 |
| ResNet-34 U-Net, ImageNet weights | 24.4 | 6.4 | .9664 | .9365 | 1.75 | 1.40 | 0.66 | .9051 | 2 | .9678 | 1.65 |

All rows except the last are trained from scratch. Against U-Mamba, FETALFusion lowers HD95 by
0.31 mm (95% interval [−0.57, −0.05]) and raises DSC by 0.0026 ([0.0008, 0.0043]), with
Holm-corrected p ≈ 1.3 × 10⁻⁵ on every metric. The ResNet-34 encoders match or exceed
FETALFusion, and ImageNet initialisation helps most. VM-UNet is trained from scratch here,
while the published model starts from ImageNet-pretrained VMamba weights, so it is a weak
baseline.

**Table II.** Component ablation, no TTA. Full model: mean over two independent training runs,
with the s.d. in the Δ columns; Δ is relative to that mean. Bold: significant after Holm
correction against each run and larger than the difference between runs.

| Variant | DSC | Δ | HD95 | Δ | NSD | Δ |
|---|---|---|---|---|---|---|
| Full model (2 runs) | .9629 | ±.0004 | 2.047 | ±.076 | .8863 | ±.0012 |
| w/o SSM branch | .9628 | −.0001 | 1.944 | −.103 | .8887 | +.0024 |
| w/o DPAF | .9628 | −.0001 | 2.135 | +.088 | .8871 | +.0008 |
| w/o landmark prior | .9589 | **−.0040** | 2.143 | +.096 | .8684 | **−.0179** |
| Shared gate, no CDFR | .9612 | **−.0017** | 2.093 | +.046 | .8777 | −.0086 |

**Table III.** Scan directions at 128², 64², 32², 16². SSM: state-space parameters (M);
Mem: peak training memory at batch 8 (GB), on one T4.

| Schedule | DSC | HD95 | NSD | SSM | ms/img | Mem |
|---|---|---|---|---|---|---|
| 1-1-1-1 | .9620 | 2.048 | .8777 | 2.44 | 22.0 | 4.64 |
| 4-1-1-1 | .9587 | 2.179 | .8670 | 2.67 | 31.4 | 6.47 |
| **4-4-1-1** (FETALFusion) | .9629 | 2.047 | .8863 | 3.20 | 35.9 | 7.18 |
| 4-4-4-4 | .9624 | 1.957 | .8797 | 9.20 | 42.4 | 7.63 |

**Head circumference** on the 200 HC-18 test images, against the dataset's reference HC:
Pearson r 0.9987, ICC(2,1) 0.9986, bias +0.44 mm, 95% limits of agreement [−6.59, +7.47] mm,
mean absolute error 2.61 mm, 88% within 5 mm.

![HD95 distribution and HD95 against head size](assets/fig2_hd95.png)

PSFHS has no pixel spacing; a nominal 0.28 mm/px is used for every method, so PSFHS
millimetre values are a fixed rescaling of pixel distances: comparisons hold, absolute PSFHS
distances are not physical. No cross-scanner, prospective or clinical-workflow evaluation has
been done, and none of these results is evidence of readiness for clinical use.

## Setup

Tested with Python 3.11 and PyTorch 2.5.

```bash
pip install -r requirements.txt
```

On a CUDA machine, add the fused selective-scan kernel that the paper's runs used (optional;
the wheels must match your CUDA and PyTorch versions):

```bash
pip install mamba-ssm causal-conv1d --no-build-isolation
```

Without it, every Mamba layer runs as plain PyTorch with the same parameters and the same
maths ([`src/models/mamba.py`](src/models/mamba.py)). That is enough for CPU inference and for
the tests, but training is slow; train on a GPU.

## Data

[HC-18](https://zenodo.org/records/1327317) (van den Heuvel et al., 2018): 999 transabdominal
training images with outline annotations, pixel spacing and reference HC (`training_set.zip`,
133 MB). [PSFHS](https://zenodo.org/records/10969427) (Chen et al., 2024): 1,358 transperineal
images at 256 x 256, of which the fetal-head class (label 2) is used (`PSFHS.zip`, 132 MB).

```bash
python main.py download
```

```bash
python main.py prepare
```

`download` puts both datasets in `data/raw/`, checks the PSFHS archive against the checksum on
its Zenodo record, and skips whatever is already there. If it cannot reach Zenodo, save
`training_set.zip` and `training_set_pixel_size_and_HC.csv` from the HC-18 record in
`data/raw/hc18/` and `PSFHS.zip` from the PSFHS record in `data/raw/psfhs/`, then run it again
to unpack them. Datasets that are already unpacked somewhere else (a Kaggle input, an earlier
download) can be used in place:

```bash
python main.py prepare --hc18 /path/to/hc18 --psfhs /path/to/psfhs
```

`prepare` fills the HC-18 outlines, takes the PSFHS head masks, writes `data/prepared/` and the
70/10/20 split in `splits/splits.csv` (1,650 / 236 / 471 images, seed 42), and prints two checks
from Section III-A of the paper: how well the filled masks reproduce the reference HC, and the
pixel spacing range of the HC-18 test images.

## Usage

Train one model; the best checkpoint by validation Dice is kept and the test split is scored:

```bash
python main.py train --model fetalfusion
```

Models: `unet`, `attention_unet`, `resunet`, `resnet34_unet`, `resnet34_unetpp`,
`transunet_lite`, `vmunet`, `umamba`, `fetalfusion`, `resnet34_unet_imagenet`.
FETALFusion ablations: `--variant no_ssm | no_dpaf | no_landmarks | shared_gate` and
`--schedule 1-1-1-1 | 4-1-1-1 | 4-4-4-4`. Training settings are in
[`configs/train.yaml`](configs/train.yaml); a run lands in `runs/<model>_seed0/`.

Score a run again, with TTA, or with the gates routed by the true acquisition type:

```bash
python main.py evaluate --run runs/fetalfusion_seed0 --tta
```

```bash
python main.py evaluate --run runs/fetalfusion_seed0 --oracle
```

Segment any image (PNG, JPEG or MHA) with a trained model. It writes a mask and an overlay per
image, and gives the head circumference when the pixel spacing is known. No acquisition type is
needed:

```bash
python main.py predict --run runs/fetalfusion_seed0 --images scan.png --spacing 0.15
```

Tables and analyses from the per-image result files:

```bash
python main.py table1 --runs runs/unet_seed0 runs/umamba_seed0 runs/fetalfusion_seed0
```

```bash
python main.py ablation --full runs/fetalfusion_seed0 runs/fetalfusion_run2 --variants runs/fetalfusion_no_ssm_seed0 runs/fetalfusion_shared_gate_seed0
```

```bash
python main.py compare runs/fetalfusion_seed0 runs/umamba_seed0 --dataset psfhs
```

```bash
python main.py hc --run runs/fetalfusion_seed0 --compare runs/umamba_seed0
```

```bash
python main.py figures --runs runs/fetalfusion_seed0 runs/umamba_seed0 runs/vmunet_seed0 --overlays
```

```bash
python main.py profile --model fetalfusion --timing
```

`errors` (Section III-G) and `gates` (Section II-B) work the same way. `python main.py <command> -h`
lists every option.

The whole paper, in order. The scripts train 18 models; the full FETALFusion took 172 minutes
on one T4 (Section III-E).

```bash
bash scripts/table1.sh
```

```bash
bash scripts/ablation.sh
```

```bash
bash scripts/analysis.sh
```

Tests (CPU, a few minutes; they build small fake copies of both datasets):

```bash
pytest -q tests
```

## Repository layout

```
main.py                 command line: download, prepare, train, evaluate, predict, analyses
configs/train.yaml      training settings shared by every model
src/models/             FETALFusion, the nine comparison models, the Mamba layer
src/data/               download, outline filling, split, dataset and augmentation
src/losses.py           Eq. 5
src/metrics.py          DSC, IoU, HD95, ASD, NSD, head circumference
src/stats.py            Wilcoxon, Holm, bootstrap, ICC(2,1), Bland-Altman
src/analysis.py         Tables I to III and Sections III-B to III-H from per-image results
src/engine.py           training and evaluation loops
src/plots.py            Fig. 2, Bland-Altman, training curves, overlays
scripts/                the three scripts above
splits/                 the split file
results/                tables written by table1 and ablation
docs/paper_and_code.md  paper-to-code map and every choice the paper leaves open
legacy/                 the spring-2026 Kaggle notebooks the project started from
tests/                  unit tests and an end-to-end run on fake data
```

## Notes

- [`docs/paper_and_code.md`](docs/paper_and_code.md) maps each part of the paper to the code
  and lists every choice where the paper is silent.
- FETALFusion and seven of the nine comparison models match the parameter counts of Table I.
  TransUNet-lite (18.7 M against 18.8 M) and VM-UNet (29.1 M against 30.0 M) are rebuilt from
  the paper's description and come close.
- The paper's numbers came from GPU runs whose kernels are not deterministic, so a retrained
  model will not give the same digits; Section III-D of the paper puts the run-to-run spread of
  the full model at 0.0004 DSC and 0.08 mm HD95.

## Citation

```bibtex
@article{bhilwarawala2026fetalfusion,
  title   = {{FETALFusion}: Resolution-Aware State-Space Modeling for Multi-Domain Fetal Head Segmentation},
  author  = {Bhilwarawala, Ammar and Bandyopadhyay, Mainak},
  journal = {arXiv preprint arXiv:2610.17951},
  year    = {2026}
}
```

Datasets: T. L. A. van den Heuvel, D. de Bruijn, C. L. de Korte and B. van Ginneken, "Automated
measurement of fetal head circumference using 2D ultrasound images," PLoS ONE 13(8): e0200412,
2018. G. Chen, J. Bai, Z. Ou, Y. Lu and H. Wang, "PSFHS: Intrapartum ultrasound image dataset for
AI-based segmentation of pubic symphysis and fetal head," Scientific Data 11: 436, 2024.

## License

Apache 2.0, see [LICENSE](LICENSE). The datasets keep their own licenses.
