#!/bin/bash
set -u
WT=.claude/worktrees/wf_b9cd5bc3-f55-2
PY=.venv/bin/python
export PYTHONPATH=$WT/src
cd "$WT"
R="$PY examples/team_cifar_local_ladder.py --data cifar"
O=runs/cifar
mkdir -p $O
# stage 1: D=1 screen, val only, analog, seed 0
$R --arms sampled --depth 1 --out $O/s1_sampled.json
for e in 0.01 0.03 0.1; do $R --arms kp --depth 1 --eta $e --out $O/s1_kp_eta$e.json; done
for l in 0.001 0.003 0.01; do $R --arms exact --depth 1 --exact-lr $l --out $O/s1_exact_lr$l.json; done
ETA=$($PY scripts/select_best.py eta $O/s1_kp_eta*.json)
XLR=$($PY scripts/select_best.py exact_lr $O/s1_exact_lr*.json)
echo "FROZEN eta=$ETA exact_lr=$XLR" | tee $O/frozen.txt
# stage 2: analog D=4 ladder seed 0 (frozen), val + test
$R --arms kp sampled --depth 4 --eta $ETA --test --out $O/s2_analog_seed0.json
# confirms (a): IF-trained, encoded IF + analog, seeds 0-2
for s in 0 1 2; do
  $R --arms kp sampled --depth 4 --eta $ETA --mode if --encode-modes if,analog --seed $s --test --out $O/c_a_seed$s.json
  $R --arms exact --depth 1 --exact-lr $XLR --mode if --encode-modes if,analog --seed $s --test --out $O/c_exact_seed$s.json
done
# confirms (b)
for s in 0 1 2; do
  $R --arms dfa kp_shuffled --depth 4 --eta $ETA --mode if --encode-modes if,analog --seed $s --test --out $O/c_b_seed$s.json
done
echo ALL_DONE
