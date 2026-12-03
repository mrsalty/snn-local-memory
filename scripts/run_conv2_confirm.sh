#!/bin/sh
# Team conv2 stack confirmation: frozen screen config, test seeds 0-2, MNIST then
# Fashion-MNIST unchanged; spike part (learned/sampled/random/layer-1/shuffled) and
# analog part.  Run from the repo root.
set -e
PY=${PY:-.venv/bin/python}
DATA=${DATA:-data}
FREEZE=outputs/conv2_screen.json
export PYTHONPATH=src
for SET in mnist fashion; do
  DIR=$DATA/mnist; [ $SET = fashion ] && DIR=$DATA/fashion-mnist
  $PY scripts/run_conv2_stack.py --data "$DIR" --freeze $FREEZE --part spike --output outputs/conv2_${SET}_spike.json
  $PY scripts/run_conv2_stack.py --data "$DIR" --freeze $FREEZE --part analog --output outputs/conv2_${SET}_analog.json
done
echo CONFIRM_DONE
