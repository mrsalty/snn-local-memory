#!/bin/bash
# Resumable queue for docs/experiments/team_cifar_standard_layer_local.md.
# Every step is skipped when its result file says done; trained layers are checkpointed.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY="${PY:-.venv/bin/python}"
R="$PY scripts/run_std_ladder.py"
O=outputs/std_ladder
mkdir -p $O
echo "$(date '+%m-%d %H:%M:%S') queue start pid $$" >> $O/progress.log
# 1. screen: val only, D=2, seed 0, analog, kp_std
for ep in 2 5; do for eta in 0.03 0.1 0.3; do
  $R run --arm kp_std --depth 2 --seed 0 --mode analog --eta $eta --epochs $ep \
    --shared-depths 1,2 --probe-depths 2 --tag screen_kp_std_eta${eta}_ep${ep} || exit 1
done; done
if [ ! -f $O/frozen.txt ]; then
  read ETA EP < <($PY scripts/select_std_screen.py $O/results/screen_*.json)
  if [ "$($PY scripts/select_std_screen.py $O/results/screen_*.json --need-extension)" = yes ]; then
    $R run --arm kp_std --depth 2 --seed 0 --mode analog --eta 1.0 --epochs $EP \
      --shared-depths 1,2 --probe-depths 2 --tag screen_kp_std_eta1.0_ep${EP} || exit 1
    read ETA EP < <($PY scripts/select_std_screen.py $O/results/screen_*.json)
  fi
  echo "$ETA $EP" > $O/frozen.txt
  echo "$(date '+%m-%d %H:%M:%S') FROZEN eta=$ETA epochs=$EP" >> $O/progress.log
fi
read ETA EP < $O/frozen.txt
conf() {  # arm mode seed
  $R run --arm $1 --depth 4 --seed $3 --mode $2 --eta $ETA --epochs $EP --test \
    --tag c_$1_$2_s$3 || exit 1
}
# 2. seed 0
conf kp_std if 0; conf dfa_std if 0; conf sampled_std if 0
conf kp_std analog 0; conf dfa_std analog 0; conf sampled_std analog 0
# 3. R2-long seed-0 checkpoints, identical probes
$R r2 --ckpt $O/r2_ckpt/net_r2_D2_s0_lr0.001_e20.pt --depth 2 --seed 0 --tag r2_D2_s0 || exit 1
$R r2 --ckpt $O/r2_ckpt/net_r2_D4_s0_lr0.001_e20.pt --depth 4 --seed 0 --tag r2_D4_s0 || exit 1
# 4. old cosine KP ladder re-run, seed 0, weights saved
$R oldkp --depth 4 --seed 0 --tag oldkp_cos_if_s0 || exit 1
# 5. seeds 1-2
for s in 1 2; do conf kp_std if $s; conf dfa_std if $s; conf sampled_std if $s; done
for s in 1 2; do conf kp_std analog $s; conf dfa_std analog $s; conf sampled_std analog $s; done
echo "$(date '+%m-%d %H:%M:%S') ALL_DONE" >> $O/progress.log
