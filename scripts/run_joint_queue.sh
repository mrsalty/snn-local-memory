#!/bin/bash
# Resumable queue for docs/experiments/team_cifar_joint_local.md (step 2B).
# Every run is skipped when its result file says done; training state is checkpointed
# every epoch and resumed.  Launch:
#   nohup scripts/run_joint_queue.sh > outputs/joint_local/queue.out 2>&1 &
#   caffeinate -i -w $!
# Optional: STEP2A_DIR=<step-2A outputs/std_ladder dir> for the supplementary re-probes.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=${PY:-../../../.venv/bin/python}
R="$PY scripts/run_joint_local.py"
O=outputs/joint_local
mkdir -p $O
echo "$(date '+%m-%d %H:%M:%S') queue start pid $$" >> $O/progress.log
# 1. screen: val only, seed 0, IF, kp_joint, 8 epochs, D4 probe
for eta in 0.01 0.03 0.1; do
  $R joint --arm kp --seed 0 --eta $eta --epochs 8 --shared-depths 4 --probe-depths 4 \
    --tag screen_kp_joint_eta${eta}_ep8 || exit 1
done
if [ ! -f $O/frozen.txt ]; then
  ETA=$($PY scripts/select_joint_screen.py $O/results/screen_kp_joint_eta*_ep8.json 2>>$O/progress.log) || exit 1
  echo "$ETA" > $O/frozen.txt
  echo "$(date '+%m-%d %H:%M:%S') FROZEN eta=$ETA (all arms; 20 epochs)" >> $O/progress.log
fi
ETA=$(cat $O/frozen.txt)
# 2. test runs, priority order
$R joint  --arm kp  --seed 0 --eta $ETA --epochs 20 --test --tag t_kp_joint_s0 || exit 1
$R greedy --arm kp  --seed 0 --eta $ETA --epochs 20 --test --tag t_kp_greedy20_s0 || exit 1
$R joint  --arm dfa --seed 0 --eta $ETA --epochs 20 --test --tag t_dfa_joint_s0 || exit 1
$R joint  --arm kp  --seed 1 --eta $ETA --epochs 20 --test --tag t_kp_joint_s1 || exit 1
$R joint  --arm kp  --seed 2 --eta $ETA --epochs 20 --test --tag t_kp_joint_s2 || exit 1
# 3. supplementary re-probes with the extended lambda grid
if [ -n "${STEP2A_DIR:-}" ]; then
  $R std --weights $STEP2A_DIR/weights/c_kp_std_if_s0.pt --seed 0 --tag sup_step2a_kp_std_if_s0 || exit 1
  $R r2 --ckpt $STEP2A_DIR/r2_ckpt/net_r2_D2_s0_lr0.001_e20.pt --depth 2 --tag sup_r2_D2_s0 || exit 1
  $R r2 --ckpt $STEP2A_DIR/r2_ckpt/net_r2_D4_s0_lr0.001_e20.pt --depth 4 --tag sup_r2_D4_s0 || exit 1
fi
echo "$(date '+%m-%d %H:%M:%S') ALL_DONE" >> $O/progress.log
