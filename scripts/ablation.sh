#!/usr/bin/env bash
# Tables II and III: the four component ablations and the three other scan schedules, each
# trained once, read against the two runs of the full model made by scripts/table1.sh.
# The Holm correction runs across all seven variants together, as in the paper.
set -euo pipefail

for v in no_ssm no_dpaf no_landmarks shared_gate; do
  python main.py train --model fetalfusion --variant "$v"
done

for s in 1-1-1-1 4-1-1-1 4-4-4-4; do
  python main.py train --model fetalfusion --schedule "$s"
  python main.py profile --model fetalfusion --schedule "$s" --timing --run "runs/fetalfusion_sched${s}_seed0"
done

python main.py ablation --full runs/fetalfusion_seed0 runs/fetalfusion_run2 --variants \
  runs/fetalfusion_no_ssm_seed0 runs/fetalfusion_no_dpaf_seed0 runs/fetalfusion_no_landmarks_seed0 \
  runs/fetalfusion_shared_gate_seed0 runs/fetalfusion_sched1-1-1-1_seed0 runs/fetalfusion_sched4-1-1-1_seed0 \
  runs/fetalfusion_sched4-4-4-4_seed0
