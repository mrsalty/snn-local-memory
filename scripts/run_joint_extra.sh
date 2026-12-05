#!/bin/bash
# Post-hoc extension of docs/experiments/team_cifar_joint_local.md (NOT predeclared; added
# 2026-12-04 21:20 after seeing kp_greedy20 s0 > kp_joint s0, while budget remained):
# kp_greedy20 seeds 1-2 at the frozen eta, to put n=3 behind the greedy-vs-joint attribution.
# Waits for the main queue (ALL_DONE) so the two never train at the same time.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=${PY:-../../../.venv/bin/python}
R="$PY scripts/run_joint_local.py"
O=outputs/joint_local
until grep -q ALL_DONE $O/progress.log; do sleep 30; done
echo "$(date '+%m-%d %H:%M:%S') extra queue start pid $$ (post-hoc, not predeclared)" >> $O/progress.log
ETA=$(cat $O/frozen.txt)
for s in 1 2; do
  $R greedy --arm kp --seed $s --eta $ETA --epochs 20 --test --tag x_kp_greedy20_s$s || exit 1
done
echo "$(date '+%m-%d %H:%M:%S') EXTRA_DONE" >> $O/progress.log
