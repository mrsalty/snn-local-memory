#!/bin/bash
# Resumable queue for docs/experiments/team_cifar_joint_fix_protocol.md (step 2C).
# Finished runs are skipped (result JSON has "done": true); training state is checkpointed
# every epoch and resumed.  Launch from the repo root:
#   nohup scripts/run_joint_fix_queue.sh > outputs/joint_fix/queue.out 2>&1 &
#   caffeinate -i -w $!
# WAIT_FOR: a progress log that must contain EXTRA_DONE before any GPU training starts
# (the step-2B post-hoc greedy-20 seeds 1-2 queue).  STEP2A_W: step-2A weights directory.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=${PY:-../../../.venv/bin/python}
R="$PY scripts/run_joint_fix.py"
O=outputs/joint_fix
REF=$O/ref2b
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
note "queue start pid $$"

# A. same-probe baselines: re-probe the step-2A weights (no training)
for arm in kp_std dfa_std sampled_std; do
  for s in 0 1 2; do
    run a_${arm}_if_s$s reprobe --weights "$STEP2A_W/c_${arm}_if_s$s.pt" --arm $arm --seed $s \
      --shared-depths ""
  done
done
note "PART_A_DONE"

# no GPU training before the step-2B extra queue has finished
if [ -n "${WAIT_FOR:-}" ]; then
  grep -q EXTRA_DONE "$WAIT_FOR" || note "waiting for EXTRA_DONE"
  until grep -q EXTRA_DONE "$WAIT_FOR"; do sleep 60; done
  note "EXTRA_DONE seen"
fi

# B. joint underfitting fix: val screen, seed 0, 20 epochs
for v in lowlr stagger reinit; do
  run s_kp_joint_${v}_s0 joint --arm kp --variant $v --seed 0 --eta 0.03 --epochs 20 \
    --shared-depths 4
done
if [ ! -f $O/frozen_B.txt ]; then
  V=$($PY scripts/select_joint_fix.py B $REF/t_kp_joint_s0.json \
      $O/results/s_kp_joint_{lowlr,stagger,reinit}_s0.json 2>>$O/progress.log) || exit 1
  echo "$V" > $O/frozen_B.txt
  note "FROZEN_B variant=$V"
fi
V=$(cat $O/frozen_B.txt)
if [ "$V" != none ]; then
  [ -f $O/weights/t_kp_joint_${V}_s0_final.pt ] || \
    cp $O/weights/s_kp_joint_${V}_s0_final.pt $O/weights/t_kp_joint_${V}_s0_final.pt
  for s in 0 1 2; do
    run t_kp_joint_${V}_s$s joint --arm kp --variant $V --seed $s --eta 0.03 --epochs 20 --test
  done
  BASE=$O/results/s_kp_joint_${V}_s0.json
else
  BASE=$REF/t_kp_joint_s0.json
fi

# C. two-layer local head on the B winner: val screen, seed 0
run s_kp_joint_${V}_head2_s0 joint --arm kp --variant $V --head2 --seed 0 --eta 0.03 \
  --epochs 20 --shared-depths 4
if [ ! -f $O/frozen_C.txt ]; then
  H=$($PY scripts/select_joint_fix.py C $BASE $O/results/s_kp_joint_${V}_head2_s0.json \
      2>>$O/progress.log) || exit 1
  echo "$H" > $O/frozen_C.txt
  note "FROZEN_C head=$H (on variant $V)"
fi
H=$(cat $O/frozen_C.txt)
if [ "$H" = head2 ]; then
  [ -f $O/weights/t_kp_joint_${V}_head2_s0_final.pt ] || \
    cp $O/weights/s_kp_joint_${V}_head2_s0_final.pt $O/weights/t_kp_joint_${V}_head2_s0_final.pt
  for s in 0 1 2; do
    run t_kp_joint_${V}_head2_s$s joint --arm kp --variant $V --head2 --seed $s --eta 0.03 \
      --epochs 20 --test
  done
fi

# D. fair DFA control: eta screen (0.03 = the step-2B run), seed 0, val
for e in 0.003 0.01; do
  run s_dfa_joint_eta${e}_s0 joint --arm dfa --seed 0 --eta $e --epochs 20 --shared-depths 4
done
if [ ! -f $O/frozen_D.txt ]; then
  E=$($PY scripts/select_joint_fix.py D $O/results/s_dfa_joint_eta0.003_s0.json \
      $O/results/s_dfa_joint_eta0.01_s0.json $REF/t_dfa_joint_s0.json 2>>$O/progress.log) || exit 1
  echo "$E" > $O/frozen_D.txt
  note "FROZEN_D dfa eta=$E"
fi
E=$(cat $O/frozen_D.txt)
if [ "$E" != 0.03 ]; then
  [ -f $O/weights/t_dfa_joint_eta${E}_s0_final.pt ] || \
    cp $O/weights/s_dfa_joint_eta${E}_s0_final.pt $O/weights/t_dfa_joint_eta${E}_s0_final.pt
  run t_dfa_joint_eta${E}_s0 joint --arm dfa --seed 0 --eta $E --epochs 20 --test
fi
for s in 1 2; do
  run t_dfa_joint_eta${E}_s$s joint --arm dfa --seed $s --eta $E --epochs 20 --test
done

# C (descriptive, lowest priority): two-layer local head on greedy-20, seed 0
run t_kp_greedy20_head2_s0 greedy2 --arm kp --seed 0 --eta 0.03 --epochs 20 --test
note "ALL_DONE"
