#!/bin/bash
# Resumable queue for docs/experiments/team_cifar_step2d_protocol.md (step 2D).
# Finished runs are skipped (result JSON has "done": true); training state is checkpointed
# every epoch and resumed.  Launch from the repo root:
#   nohup scripts/run_step2d_queue.sh > outputs/step2d/queue.out 2>&1 &
#   caffeinate -i -w $!
# outputs/step2d/ref/ must hold the step-2B baselines t_kp_greedy20_s0.json (pred,
# greedy-20) and t_kp_joint_s0.json (plain joint), copied from
# docs/experiments/results/team_cifar_joint_fix/ref2b/.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=${PY:-.venv/bin/python}
R="$PY scripts/run_step2d.py"
O=outputs/step2d
REF=$O/ref
mkdir -p $O/results $O/weights
ts() { date '+%m-%d %H:%M:%S'; }
note() { echo "$(ts) $*" >> $O/progress.log; }
done_tag() { grep -q '"done": true' "$O/results/$1.json" 2>/dev/null; }
# Before each run: on battery below 30 % -> wait for AC power (poll every 2 min).
power() {
  local said=0
  while true; do
    local b pct
    b=$(pmset -g batt)
    pct=$(echo "$b" | grep -Eo '[0-9]+%' | head -1 | tr -d %)
    if echo "$b" | grep -q "AC Power" || [ "${pct:-0}" -ge 30 ]; then break; fi
    [ $said = 0 ] && note "power wait: on battery at ${pct}% (< 30 %), waiting for AC"
    said=1
    sleep 120
  done
  [ $said = 1 ] && note "power ok: $(echo "$b" | grep -Eo "'[^']+'|[0-9]+%" | tr '\n' ' ')"
  return 0
}
run() {  # run TAG args...
  local tag=$1; shift
  done_tag "$tag" && return 0
  power
  $R "$@" --tag "$tag" || { note "FAILED $tag"; exit 1; }
}
reuse() {  # reuse SCREEN_TAG TEST_TAG: the seed-0 test run scores the screen's final layers
  [ -f $O/weights/$2_final.pt ] || cp $O/weights/$1_final.pt $O/weights/$2_final.pt
}
note "queue start pid $$"

# Part 2 (Q2): local objectives under greedy-20, val screen, seed 0
for obj in frozenhead predsim; do
  run s_greedy20_${obj}_s0 greedy --objective $obj --seed 0 --shared-depths 4
done
if [ ! -f $O/frozen_P2.txt ]; then
  OBJ=$($PY scripts/select_step2d.py P2 $REF/t_kp_greedy20_s0.json \
      $O/results/s_greedy20_frozenhead_s0.json $O/results/s_greedy20_predsim_s0.json \
      2>>$O/progress.log) || exit 1
  echo "$OBJ" > $O/frozen_P2.txt
  note "FROZEN_P2 objective=$OBJ"
fi
OBJ=$(cat $O/frozen_P2.txt)
if [ "$OBJ" != pred ]; then
  reuse s_greedy20_${OBJ}_s0 t_greedy20_${OBJ}_s0
  for s in 0 1 2; do
    run t_greedy20_${OBJ}_s$s greedy --objective $OBJ --seed $s --test
  done
fi
note "PART2_DONE"

# Part 1 (Q1): EMA target copy for joint training, val screen, seed 0
for tau in 0.99 0.999; do
  run s_joint_ema${tau}_s0 joint --objective pred --tau $tau --seed 0 --shared-depths 4
done
if [ ! -f $O/frozen_P1.txt ]; then
  TAU=$($PY scripts/select_step2d.py P1 $REF/t_kp_joint_s0.json \
      $O/results/s_joint_ema0.99_s0.json $O/results/s_joint_ema0.999_s0.json \
      2>>$O/progress.log) || exit 1
  echo "$TAU" > $O/frozen_P1.txt
  note "FROZEN_P1 tau=$TAU"
fi
TAU=$(cat $O/frozen_P1.txt)
if [ "$TAU" != none ]; then
  reuse s_joint_ema${TAU}_s0 t_joint_ema${TAU}_s0
  for s in 0 1 2; do
    run t_joint_ema${TAU}_s$s joint --objective pred --tau $TAU --seed $s --test
  done
fi
note "PART1_DONE"

# Descriptive (lowest priority): the best-val new objective under plain joint-20, seed 0
if [ "$OBJ" != pred ]; then
  DOBJ=$OBJ
else
  DOBJ=$($PY scripts/select_step2d.py BEST $O/results/s_greedy20_frozenhead_s0.json \
      $O/results/s_greedy20_predsim_s0.json 2>>$O/progress.log) || exit 1
fi
note "descriptive joint objective=$DOBJ"
run d_joint_${DOBJ}_s0 joint --objective $DOBJ --seed 0 --test
note "ALL_DONE"
