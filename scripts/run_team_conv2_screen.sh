#!/bin/sh
# team_conv2_baselines validation screens (MNIST, seed 0).  Usage: sh scripts/run_team_conv2_screen.sh {plain|wtaA}
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
D=${D:-data}
export PYTHONPATH=src
case "$1" in
  plain)
    for m in mlp_512 cnn1 cnn2; do
      $PY scripts/run_conv2_baselines.py --data $D/mnist --model $m \
        --output outputs/team_conv2_baselines_screen_$m.json
    done ;;
  wtaA)
    $PY scripts/run_conv2_baselines.py --data $D/mnist --model cnn2_wta --grads hard st \
      --lrs 1e-3 --wds 0 --output outputs/team_conv2_baselines_screen_cnn2_wta_A.json ;;
esac
