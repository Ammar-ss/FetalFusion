#!/usr/bin/env bash
# Table I: train the ten models once and FETALFusion a second time, score every model on the
# test split with and without four-view flip TTA, time it, and write results/table1.md.
#
# Run from the repository root after `python main.py download` and `python main.py prepare`.
# Needs a CUDA GPU (the paper used one T4, 16 GB); install mamba-ssm for the fused kernel.
set -euo pipefail

MODELS="unet attention_unet resunet resnet34_unet resnet34_unetpp transunet_lite vmunet umamba fetalfusion resnet34_unet_imagenet"

for m in $MODELS; do
  python main.py train --model "$m"
  python main.py evaluate --run "runs/${m}_seed0" --tta
  python main.py profile --model "$m" --timing --run "runs/${m}_seed0"
done

# Second run of the full model with the same settings (Section III-D). The two runs differ
# through non-deterministic GPU kernels and data-loader order, as in the paper.
python main.py train --model fetalfusion --name fetalfusion_run2
python main.py evaluate --run runs/fetalfusion_run2 --tta

RUNS=""
for m in $MODELS; do RUNS="$RUNS runs/${m}_seed0"; done
# shellcheck disable=SC2086
python main.py table1 --runs $RUNS --reference runs/fetalfusion_seed0
