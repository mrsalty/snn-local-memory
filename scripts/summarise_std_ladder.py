"""Tables and gates for docs/experiments/team_cifar_standard_layer_local.md.

  python scripts/summarise_std_ladder.py [results_dir]   (default outputs/std_ladder/results)
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/std_ladder/results")
cells = defaultdict(dict)  # (arm, mode, readout, depth) -> {seed: test}
vals = defaultdict(dict)
for f in sorted(root.glob("*.json")):
    if f.name.startswith("screen_"):
        continue
    d = json.loads(f.read_text())
    for r in d["rows"]:
        for ro in ("shared", "logreg"):
            if ro in r and "test" in r[ro]:
                key = (r["arm"], r["mode"], ro, r["depth"])
                cells[key][r["seed"]] = r[ro]["test"]
                vals[key][r["seed"]] = r[ro]["val"]


def fmt(key):
    v = cells.get(key)
    if not v:
        return "-"
    xs = [v[s] for s in sorted(v)]
    if len(xs) == 1:
        return f"{xs[0]:.2f} (n=1)"
    return f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f} (n={len(xs)})"


arms = [("kp_std", "if"), ("dfa_std", "if"), ("sampled_std", "if"), ("kp_std", "analog"),
        ("dfa_std", "analog"), ("sampled_std", "analog"), ("kp_cosine_old", "if"),
        ("R2long_cnn", "analog")]
for ro in ("logreg", "shared"):
    depths = (2, 4) if ro == "logreg" else (1, 2, 3, 4)
    print(f"\n### Test %, readout = {ro}\n")
    print("| arm | mode | " + " | ".join(f"D{d}" for d in depths) + " |")
    print("|---|---|" + "---|" * len(depths))
    for arm, mode in arms:
        print(f"| {arm} | {mode} | " + " | ".join(fmt((arm, mode, ro, d)) for d in depths) + " |")


def paired(a, b, ro, d):
    x, y = cells.get(a + (ro, d), {}), cells.get(b + (ro, d), {})
    return {s: round(x[s] - y[s], 2) for s in sorted(set(x) & set(y))}


print("\n### Paired differences (test, per seed)\n")
for ro in ("logreg", "shared"):
    for d in (2, 4):
        for mode in ("if", "analog"):
            print(f"- {ro} D{d} {mode}: kp_std - dfa_std {paired(('kp_std', mode), ('dfa_std', mode), ro, d)};"
                  f" kp_std - sampled_std {paired(('kp_std', mode), ('sampled_std', mode), ro, d)}")
print("\n### Gates\n")
old = cells.get(("kp_cosine_old", "if", "logreg", 4), {})
kp_if4 = cells.get(("kp_std", "if", "logreg", 4), {})
if old and kp_if4:
    m = st.mean(kp_if4.values())
    print(f"- G1: kp_std IF D4 logreg mean {m:.2f} (n={len(kp_if4)}) vs old KP {old[0]:.2f} + 3 ="
          f" {old[0] + 3:.2f} -> {'PASS' if m >= old[0] + 3 else 'FAIL'}; seed-0 paired"
          f" {kp_if4.get(0, float('nan')) - old[0]:+.2f}")
sh = cells.get(("kp_std", "if", "shared", 4), {})
if sh:
    print(f"- G1 secondary (shared): kp_std IF D4 {st.mean(sh.values()):.2f} vs 73.98")
for mode in ("if", "analog"):
    g2 = paired(("kp_std", mode), ("dfa_std", mode), "logreg", 4)
    if g2:
        print(f"- G2 ({mode}, logreg D4): {g2} -> {'PASS' if all(v > 0 for v in g2.values()) else 'FAIL'}")
for d in (2, 4):
    r2 = cells.get(("R2long_cnn", "analog", "logreg", d), {})
    for mode in ("analog", "if"):
        kp = cells.get(("kp_std", mode, "logreg", d), {})
        if r2 and kp:
            gap0 = r2[0] - kp[0] if 0 in kp else float("nan")
            gapm = r2[0] - st.mean(kp.values())
            flag = ""
            if d == 4 and mode == "analog":
                flag = " -> " + ("SUCCESS (<= 6)" if gap0 <= 6 else "FAIL (> 6)")
            print(f"- G3 D{d} kp_std {mode}: R2 {r2[0]:.2f} - kp seed0 = {gap0:+.2f};"
                  f" - kp mean (n={len(kp)}) = {gapm:+.2f}{flag}")
