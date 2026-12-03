"""Sequential driver for the SHD temporal track (predeclared protocol).

Phase 1 (selection, seed 0): learning-rate grid per arm, 12 epochs, best-val epoch.
  gru {1e-3,3e-3,1e-2}; bptt {1e-3,3e-3}; reservoir {3e-3,1e-2}; eprop_kp {1e-3,3e-3}.
  eprop_rf reuses the lr selected for eprop_kp (control differs only in feedback).
Phase 2: seeds 1,2 at the selected lr (seed 0 reuses the selection run); eprop_rf seeds 0-2.
Phase 3 (supplementary, not part of the pass/kill decision): eprop_sym seed 0;
  gru and bptt seed 0 at 40 epochs (training-budget ceiling).
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNS = os.path.join(HERE, "runs")
PY = sys.executable
EPOCHS = 12
GRID = {"gru": [1e-3, 3e-3, 1e-2], "bptt": [1e-3, 3e-3], "reservoir": [3e-3, 1e-2],
        "eprop_kp": [1e-3, 3e-3]}
os.makedirs(RUNS, exist_ok=True)


def run(arm, seed, lr, epochs=EPOCHS, tag=""):
    out = os.path.join(RUNS, f"{arm}{tag}_s{seed}_lr{lr:g}.json")
    if not os.path.exists(out):
        cmd = [PY, os.path.join(HERE, "shd_temporal.py"), "--arm", arm, "--seed", str(seed),
               "--lr", str(lr), "--epochs", str(epochs), "--out", out,
               "--data", os.path.join(ROOT, "data_shd", "shd_binned.npz")]
        print(">>", " ".join(cmd[2:]), flush=True)
        subprocess.run(cmd, check=True)
    with open(out) as f:
        return json.load(f)


def main():
    sel = {}
    for arm in ["gru", "bptt", "reservoir", "eprop_kp"]:
        res = [run(arm, 0, lr) for lr in GRID[arm]]
        best = max(res, key=lambda r: r["val_acc"])
        sel[arm] = best["lr"]
        print("SELECTED", arm, best["lr"], best["val_acc"], flush=True)
    sel["eprop_rf"] = sel["eprop_kp"]
    with open(os.path.join(RUNS, "selection.json"), "w") as f:
        json.dump(sel, f)
    for arm in ["gru", "bptt", "reservoir", "eprop_kp", "eprop_rf"]:
        for seed in (0, 1, 2):
            run(arm, seed, sel[arm])
    run("eprop_sym", 0, sel["eprop_kp"])
    run("gru", 0, sel["gru"], epochs=40, tag="_ep40")
    run("bptt", 0, sel["bptt"], epochs=40, tag="_ep40")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
