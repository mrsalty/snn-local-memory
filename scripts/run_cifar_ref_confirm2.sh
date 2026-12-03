#!/bin/bash
# Stage 2b (budget fallback re-ordering, 18:55): replaces the remainder of
# run_cifar_ref_confirm.sh after R1 D3 seed 0. Same frozen configs, same code;
# only the ORDER changes so the cheapest / most informative cells finish first.
set -u
WT=.claude/worktrees/wf_b9cd5bc3-f55-1
PY=.venv/bin/python
export PYTHONPATH=$WT/src
cd "$WT"
while kill -0 29216 2>/dev/null; do sleep 30; done
R="$PY scripts/run_cifar_reference_ladder.py"
LRW=0.003; WDW=5e-4; LRC=0.001; WDC=5e-4
for d in 1 2 3 4; do $R bp --kind cnn --depth $d --seed 0 --lr $LRC --wd $WDC; done
for s in 1 2; do for rule in sampled random instar; do $R local --rule $rule --seed $s --modes if; done; done
$R bp --kind wta --depth 4 --seed 0 --lr $LRW --wd $WDW --modes analog,if
for d in 1 2 3 4; do for s in 1 2; do
  $R bp --kind cnn --depth $d --seed $s --lr $LRC --wd $WDC
  $R bp --kind wta --depth $d --seed $s --lr $LRW --wd $WDW --modes if
done; done
echo CONFIRM2_DONE
