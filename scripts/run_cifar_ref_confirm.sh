#!/bin/bash
# Stage 2 (frozen configs): usage run_cifar_ref_confirm.sh LR_WTA WD_WTA LR_CNN WD_CNN
set -u
LRW=$1; WDW=$2; LRC=$3; WDC=$4
WT=.claude/worktrees/wf_b9cd5bc3-f55-1
PY=.venv/bin/python
export PYTHONPATH=$WT/src
cd "$WT"
R="$PY scripts/run_cifar_reference_ladder.py"
for d in 1 2 3 4; do $R bp --kind wta --depth $d --seed 0 --lr $LRW --wd $WDW --modes analog,if; done
for d in 1 2 3 4; do $R bp --kind cnn --depth $d --seed 0 --lr $LRC --wd $WDC; done
for s in 1 2; do for rule in sampled random instar; do $R local --rule $rule --seed $s --modes if; done; done
for d in 1 2 3 4; do for s in 1 2; do
  $R bp --kind cnn --depth $d --seed $s --lr $LRC --wd $WDC
  $R bp --kind wta --depth $d --seed $s --lr $LRW --wd $WDW --modes if
done; done
echo CONFIRM_DONE
