#!/bin/sh
# team_conv2_baselines end to end at a reduced epoch count (dated deviation 2026-12-03 in the doc).
# Screens (MNIST validation, seed 0) then frozen confirms (seeds 0-2, MNIST then Fashion-MNIST).
# Parallel streams on one MPS device; each stage waits for the files it needs.
# Usage: EPOCHS=8 sh scripts/run_team_conv2_all.sh   (logs in outputs/team_conv2_*.log)
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
D=${D:-data}
E=${EPOCHS:-8}
export PYTHONPATH=src
O=outputs
R="$PY scripts/run_conv2_baselines.py --epochs $E"

confirm() {  # model freeze
  for ds in mnist fashion-mnist; do
    $PY scripts/run_conv2_baselines.py --data $D/$ds --model "$1" --freeze "$2" \
      --output $O/team_conv2_baselines_${ds}_$1.json
  done
}

plain() {
  for m in mlp_512 cnn1 cnn2; do
    $R --data $D/mnist --model $m --output $O/team_conv2_baselines_screen_$m.json
  done
  for m in mlp_512 cnn1 cnn2; do
    confirm $m $O/team_conv2_baselines_screen_$m.json
  done
  echo PLAIN_DONE
}

wta_stage() {  # tag grad lr
  $R --data $D/mnist --model cnn2_wta --grads "$2" --lrs "$3" --wds 0 \
    --output $O/team_conv2_baselines_screen_cnn2_wta_$1.json
}

wta() {
  wta_stage A_hard hard 1e-3 > $O/team_conv2_wtaA_hard.log 2>&1 &
  wta_stage A_st st 1e-3 > $O/team_conv2_wtaA_st.log 2>&1 &
  wait
  $PY scripts/merge_team_conv2_screens.py $O/team_conv2_baselines_screen_cnn2_wta_A.json \
    $O/team_conv2_baselines_screen_cnn2_wta_A_hard.json $O/team_conv2_baselines_screen_cnn2_wta_A_st.json
  G=$($PY -c "import json;print(json.load(open('$O/team_conv2_baselines_screen_cnn2_wta_A.json'))['frozen']['grad'])")
  echo "stage A winner: $G"
  wta_stage B_lo "$G" 3e-4 > $O/team_conv2_wtaB_lo.log 2>&1 &
  wta_stage B_hi "$G" 3e-3 > $O/team_conv2_wtaB_hi.log 2>&1 &
  wait
  $PY scripts/merge_team_conv2_screens.py $O/team_conv2_baselines_screen_cnn2_wta.json \
    $O/team_conv2_baselines_screen_cnn2_wta_A.json \
    $O/team_conv2_baselines_screen_cnn2_wta_B_lo.json $O/team_conv2_baselines_screen_cnn2_wta_B_hi.json
  F=$O/team_conv2_baselines_screen_cnn2_wta.json
  $PY scripts/run_conv2_baselines.py --data $D/mnist --model cnn2_wta --freeze $F \
    --output $O/team_conv2_baselines_mnist_cnn2_wta.json > $O/team_conv2_wta_confirm_mnist.log 2>&1 &
  $PY scripts/run_conv2_baselines.py --data $D/fashion-mnist --model cnn2_wta --freeze $F \
    --output $O/team_conv2_baselines_fashion-mnist_cnn2_wta.json > $O/team_conv2_wta_confirm_fashion.log 2>&1 &
  wait
  echo WTA_DONE
}

plain > $O/team_conv2_plain.log 2>&1 &
wta > $O/team_conv2_wta.log 2>&1 &
wait
echo ALL_DONE
