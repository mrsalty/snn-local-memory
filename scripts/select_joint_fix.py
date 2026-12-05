"""Predeclared selection rules for step 2C (docs/experiments/team_cifar_joint_fix_protocol.md).

Validation only (seed 0), D4 logistic-probe val accuracy.  Prints the selection on stdout
and the candidate table on stderr.

  select_joint_fix.py B  <json>...   variant: best val; any candidate within 0.3 pt of the
                                     best -> the simplest (none < lowlr < stagger < reinit)
  select_joint_fix.py C  <base json> <head2 json>
                                     head2 only if its val > base val + 0.3, else head1
  select_joint_fix.py D  <json>...   DFA eta: best val; within 0.3 pt -> the smallest eta
"""

import json
import sys

SIMPLE = ["none", "lowlr", "stagger", "reinit"]


def d4_val(path: str) -> float:
    res = json.load(open(path))
    if not res.get("done"):
        sys.exit(f"not done: {path}")
    return next(r for r in res["rows"] if r["depth"] == 4)["logreg"]["val"], res["args"]


def main():
    rule, paths = sys.argv[1], sys.argv[2:]
    rows = [(p, *d4_val(p)) for p in paths]
    for p, v, a in rows:
        print(f"{p}: D4 logreg val {v:.2f} variant={a.get('variant', 'none')} "
              f"head2={a.get('head2', False)} arm={a.get('arm')} eta={a.get('eta')}",
              file=sys.stderr)
    if rule == "B":
        best = max(v for _, v, _ in rows)
        ok = [a.get("variant", "none") for _, v, a in rows if v >= best - 0.3]
        print(min(ok, key=SIMPLE.index))
    elif rule == "C":
        (_, base, _), (_, h2, _) = rows
        print("head2" if h2 > base + 0.3 else "head1")
    elif rule == "D":
        best = max(v for _, v, _ in rows)
        print(f"{min(a['eta'] for _, v, a in rows if v >= best - 0.3):g}")
    else:
        sys.exit(f"unknown rule {rule}")


if __name__ == "__main__":
    main()
