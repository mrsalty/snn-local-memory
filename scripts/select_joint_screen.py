"""Predeclared tie rule for the step-2B screen (docs/experiments/team_cifar_joint_local.md).

Best D4 logistic-probe val accuracy; if another eta is within 0.3 pt of the best, prefer the
smallest such eta.  Prints ``ETA`` on stdout and the table on stderr.
"""

import json
import sys

rows = []
for path in sys.argv[1:]:
    res = json.load(open(path))
    if not res.get("done"):
        sys.exit(f"not done: {path}")
    d4 = next(r for r in res["rows"] if r["depth"] == 4)
    rows.append((res["args"]["eta"], d4["logreg"]["val"], d4["logreg"]["lam"]))
best = max(v for _, v, _ in rows)
eta = min(e for e, v, _ in rows if v >= best - 0.3)
for e, v, lam in sorted(rows):
    print(f"eta {e:g}: D4 logreg val {v:.2f} (lam {lam:g})", file=sys.stderr)
print(f"{eta:g}")
