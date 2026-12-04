"""Apply the predeclared screen rule (team_cifar_standard_layer_local.md).

Highest logreg val at D=2; cells within 0.3 pt of the best: prefer 2 epochs, then the
smaller eta.  Prints "eta epochs".  With --need-extension prints "yes" when eta 0.3 wins
by more than 0.3 pt over eta 0.1 at the chosen epochs.
"""
import json
import sys
from pathlib import Path

files = [Path(p) for p in sys.argv[1:] if not p.startswith("--")]
cells = []
for f in files:
    d = json.loads(f.read_text())
    if not d.get("done"):
        continue
    row = [r for r in d["rows"] if r["depth"] == 2 and "logreg" in r][0]
    cells.append((row["logreg"]["val"], d["args"]["eta"], d["args"]["epochs"]))
best = max(c[0] for c in cells)
near = [c for c in cells if c[0] >= best - 0.3]
near.sort(key=lambda c: (c[2], c[1]))
_, eta, ep = near[0]
if "--need-extension" in sys.argv:
    at = {c[1]: c[0] for c in cells if c[2] == ep}
    print("yes" if eta == 0.3 and at.get(0.3, 0) > at.get(0.1, 0) + 0.3 else "no")
else:
    print(eta, ep)
