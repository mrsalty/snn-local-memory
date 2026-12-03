"""Predeclared selection: highest val at D=1; within 0.1 pt of the best -> smallest value."""
import json
import sys

rows = []
for path in sys.argv[2:]:
    d = json.loads(open(path).read())
    rows.append((d["args"][sys.argv[1]], [r["val"] for r in d["rows"] if r["depth"] == 1][0]))
top = max(v for _, v in rows)
print(min(x for x, v in rows if v >= top - 0.1))
