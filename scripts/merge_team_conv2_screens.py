"""Merge cnn2_wta screen JSONs that ran as parallel processes; select as run_conv2_baselines does.

Selection rule (identical to run_conv2_baselines.main): among runs whose every epoch had a
finite loss, the highest validation accuracy; the first in input order wins ties.
Usage: merge_team_conv2_screens.py OUT IN1 [IN2 ...]
"""

import json
import sys
from pathlib import Path


def main():
    out, *inputs = map(Path, sys.argv[1:])
    reports = [json.loads(p.read_text()) for p in inputs]
    if len({r["model"] for r in reports}) != 1 or any(r["evaluation"] != "validation" for r in reports):
        raise ValueError("inputs must be validation screens of one model")
    merged = {k: v for k, v in reports[0].items() if k not in ("screen", "frozen")}
    merged["merged_from"] = [str(p) for p in inputs]
    merged["screen"] = [row for r in reports for row in r["screen"]]
    finite = [r for r in merged["screen"] if all(h["finite"] for h in r["history"])]
    best = max(finite, key=lambda r: r["accuracy"])
    merged["frozen"] = {k: best[k] for k in ("lr", "weight_decay", "grad", "epochs")}
    merged["frozen"]["validation_accuracy"] = best["accuracy"]
    merged["unstable"] = [{k: r[k] for k in ("lr", "weight_decay", "grad")}
                          for r in merged["screen"] if r not in finite]
    out.write_text(json.dumps(merged, indent=2) + "\n")
    print(json.dumps(merged["frozen"]))


if __name__ == "__main__":
    main()
