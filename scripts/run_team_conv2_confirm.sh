#!/bin/sh
# Test confirms (seeds 0-2) of frozen configs; Fashion-MNIST reuses the MNIST freeze unchanged.
# Usage: sh scripts/run_team_conv2_confirm.sh <model> <freeze.json>
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
D=${D:-data}
export PYTHONPATH=src
for ds in mnist fashion-mnist; do
  $PY scripts/run_conv2_baselines.py --data $D/$ds --model "$1" --freeze "$2" \
    --output outputs/team_conv2_baselines_${ds}_$1.json
done
