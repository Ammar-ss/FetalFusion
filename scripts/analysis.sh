#!/usr/bin/env bash
# Sections III-B to III-H from the runs of scripts/table1.sh: run-to-run variation, label-free
# against true-label routing, the domain gates, where the errors are, HC agreement, Fig. 2.
set -euo pipefail
FF=runs/fetalfusion_seed0
UM=runs/umamba_seed0

# III-B: FETALFusion against U-Mamba by acquisition type, and the second run against U-Mamba
python main.py compare $FF $UM --dataset psfhs
python main.py compare $FF $UM --dataset hc18
python main.py compare runs/fetalfusion_run2 $UM

# III-C: averaged gates (no label) against routing with the true acquisition type
python main.py evaluate --run $FF --oracle
python main.py evaluate --run $FF --oracle --tta
python main.py compare $FF/test.csv $FF/test_oracle.csv
python main.py compare $FF/test_tta.csv $FF/test_tta_oracle.csv
python main.py gates --run $FF

# III-D: the two runs of the full model
python main.py compare $FF runs/fetalfusion_run2

# III-G and III-H
python main.py errors --run $FF
python main.py errors --run $UM
python main.py hc --run $FF --compare $UM
python main.py hc --run $UM
python main.py hc --run runs/resnet34_unet_imagenet_seed0

# Fig. 2a (all three runs) and 2b (first filled, second hollow), Bland-Altman, training curves, overlays
python main.py figures --runs $FF $UM runs/vmunet_seed0 --overlays
