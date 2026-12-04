#!/bin/zsh
# Sequential queue for docs/experiments/team_cifar_backprop_ceilings.md (one process at a time).
cd "$(dirname $0)/.."
export PYTHONPATH=src
P="${PY:-.venv/bin/python}"
R() { $P scripts/run_cifar_backprop_ceilings.py run "$@"; }
set -e
# 1. R1' screen (val only, D=2, seed 0)
R --arm r1p --depth 2 --seed 0 --lr 0.001 --val-only
R --arm r1p --depth 2 --seed 0 --lr 0.003 --val-only
# predeclared selection: IF shared-readout val; tie (<0.3) -> own-head val
LR=$($P - <<'PY'
import json
rows=[json.loads(l) for l in open("outputs/cifar_ceiling/results.jsonl")]
rows=[r for r in rows if r["arm"].startswith("R1prime") and r["depth"]==2 and r["seed"]==0 and r["val_only"]]
a,b=sorted(rows,key=lambda r:-r["if"]["val"])[:2]
best=a if a["if"]["val"]-b["if"]["val"]>=0.3 else max((a,b),key=lambda r:r["head_val"])
print(best["lr"])
PY
)
echo "$(date +%T) SELECTED R1' lr=$LR" | tee outputs/cifar_ceiling/selected_lr.txt
# 2. priority seed-0 cells
R --arm r1p --depth 2 --seed 0 --lr $LR
R --arm r2 --depth 2 --seed 0 --lr 0.001
R --arm r2 --depth 4 --seed 0 --lr 0.001
R --arm r1p --depth 4 --seed 0 --lr $LR
# 3. D=1, D=3 seed 0
for D in 1 3; do
  R --arm r2 --depth $D --seed 0 --lr 0.001
  R --arm r1p --depth $D --seed 0 --lr $LR
done
# 4. seeds 1-2 by increasing depth
for D in 1 2 3 4; do for S in 1 2; do
  R --arm r2 --depth $D --seed $S --lr 0.001
  R --arm r1p --depth $D --seed $S --lr $LR
done; done
echo "$(date +%T) QUEUE DONE"
