"""Predeclared selection rules for step 2D (docs/experiments/team_cifar_step2d_protocol.md).

Validation only (seed 0), D4 logistic-probe val accuracy.  Prints the selection on stdout
and the candidate table on stderr.  For P2 / P1 the first JSON is the baseline.

  select_step2d.py P2 <pred json> <frozenhead json> <predsim json>
      -> pred | frozenhead | predsim   (pred if within 0.3 pt of the best, else the best)
  select_step2d.py P1 <plain joint json> <ema json>...
      -> none | <tau>                  (none if within 0.3 pt of the best, else the best tau)
  select_step2d.py BEST <json>...      -> objective with the highest val (descriptive run)
"""

import json
import sys

TIE = 0.3


def d4_val(path: str):
    res = json.load(open(path))
    if not res.get("done"):
        sys.exit(f"not done: {path}")
    return next(r for r in res["rows"] if r["depth"] == 4)["logreg"]["val"], res["args"]


def main():
    rule, paths = sys.argv[1], sys.argv[2:]
    if rule not in ("P1", "P2", "BEST"):
        sys.exit(f"unknown rule {rule}")
    rows = []
    for p in paths:
        v, a = d4_val(p)
        if rule == "P1":
            tau = a.get("tau", 0.0) or 0.0
            name = "none" if tau <= 0 else f"{tau:g}"
        else:
            name = a.get("objective", "pred")
        rows.append((name, v))
        print(f"{p}: D4 logreg val {v:.2f} -> {name}", file=sys.stderr)
    best_name, best_val = max(rows, key=lambda r: r[1])
    if rule == "BEST":
        print(best_name)
        return
    base_name, base_val = rows[0]
    print(base_name if base_val >= best_val - TIE else best_name)


if __name__ == "__main__":
    main()
