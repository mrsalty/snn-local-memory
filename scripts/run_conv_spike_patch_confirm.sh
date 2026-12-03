#!/bin/sh
# Experiment 032/032b confirmation: frozen screen config, test seeds 0-2, MNIST then
# Fashion-MNIST unchanged, then backprop references on both.  Run from the repo root.
set -e
PY=${PY:-.venv/bin/python}
DATA=${DATA:-data}
FREEZE=outputs/032b_screen.json
export PYTHONPATH=src
$PY scripts/run_conv_competitive_classifier.py --data "$DATA/mnist" --freeze $FREEZE --output outputs/032_mnist_confirm.json
$PY scripts/run_conv_competitive_classifier.py --data "$DATA/fashion-mnist" --freeze $FREEZE --output outputs/032_fashion_confirm.json
$PY scripts/run_conv_competitive_classifier.py --data "$DATA/mnist" --freeze $FREEZE --baselines --output outputs/032_mnist_baselines.json
$PY scripts/run_conv_competitive_classifier.py --data "$DATA/fashion-mnist" --freeze $FREEZE --baselines --output outputs/032_fashion_baselines.json
echo CONFIRM_DONE
