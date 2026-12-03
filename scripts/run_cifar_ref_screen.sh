#!/bin/bash
# Stage 1: wait for data, R1/R2 val-only screening at D=2 seed 0, then local arms seed 0.
set -u
WT=.claude/worktrees/wf_b9cd5bc3-f55-1
PY=.venv/bin/python
export PYTHONPATH=$WT/src
cd "$WT"
until [ -f data/cifar-10/cifar-10-batches-py/test_batch ]; do sleep 60; done
sleep 20
R="$PY scripts/run_cifar_reference_ladder.py"
for lr in 0.001 0.003; do $R bp --kind wta --depth 2 --seed 0 --lr $lr --wd 5e-4 --val-only --modes analog; done
for lr in 0.001 0.003; do for wd in 5e-4 5e-2; do
  $R bp --kind cnn --depth 2 --seed 0 --lr $lr --wd $wd --val-only; done; done
for rule in sampled random instar; do $R local --rule $rule --seed 0 --modes analog,if; done
echo SCREEN_DONE
