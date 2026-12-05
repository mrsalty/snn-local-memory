"""Tables and gates for docs/experiments/team_cifar_joint_local.md.

  python scripts/summarise_joint_local.py docs/experiments/results/team_cifar_joint_local
"""

import json
import statistics
import sys
from pathlib import Path

GREEDY5_D4, R2_D4, R2_D2 = 71.74, 82.71, 77.72
root = Path(sys.argv[1])
runs = {p.stem: json.loads(p.read_text()) for p in sorted(root.glob("*.json"))}


def row(res, d):
    return next((r for r in res["rows"] if r["depth"] == d), None)


print("## Screen (val, seed 0, kp_joint, 8 epochs)\n")
print("| eta | D4 logreg val | lam | D4 shared val | head train acc L1-L4 |")
print("|---|---|---|---|---|")
for tag, res in runs.items():
    if tag.startswith("screen") and res.get("done"):
        r = row(res, 4)
        acc = " / ".join(f"{i['head_train_acc_last_epoch']:.3f}" for i in res["layer_info"])
        print(f"| {res['args']['eta']:g} | {r['logreg']['val']:.2f} | {r['logreg']['lam']:g} | "
              f"{r['shared']['val']:.2f} | {acc} |")

print("\n## Test runs (IF)\n")
print("| run | D2 logreg val | D2 logreg test | D4 logreg val | D4 logreg test | lam D2/D4 | "
      "D4 logreg train | shared test D1/D2/D3/D4 | head train acc L1-L4 | train min |")
print("|---|---|---|---|---|---|---|---|---|---|")
test = {}
for tag, res in runs.items():
    if not tag.startswith(("t_", "x_")) or not res.get("done"):
        continue
    r2, r4 = row(res, 2), row(res, 4)
    test[tag] = (r2["logreg"]["test"], r4["logreg"]["test"])
    sh = "/".join(f"{row(res, d)['shared']['test']:.2f}" for d in (1, 2, 3, 4))
    acc = " / ".join(f"{i['head_train_acc_last_epoch']:.3f}" for i in res["layer_info"])
    print(f"| {tag} | {r2['logreg']['val']:.2f} | {r2['logreg']['test']:.2f} | "
          f"{r4['logreg']['val']:.2f} | {r4['logreg']['test']:.2f} | "
          f"{r2['logreg']['lam']:g}/{r4['logreg']['lam']:g} | {r4['logreg']['train']:.2f} | {sh} | "
          f"{acc} | {res['train_seconds_this_launch'] / 60:.0f} |")

sup = {t: r for t, r in runs.items() if t.startswith("sup_") and r.get("done")}
if sup:
    print("\n## Supplementary re-probes (extended lambda grid)\n")
    print("| run | depth | logreg val | logreg test | lam |")
    print("|---|---|---|---|---|")
    for tag, res in sup.items():
        for r in res["rows"]:
            if "logreg" in r:
                print(f"| {tag} | {r['depth']} | {r['logreg']['val']:.2f} | "
                      f"{r['logreg']['test']:.2f} | {r['logreg']['lam']:g} |")

kp = [v for t, v in test.items() if t.startswith("t_kp_joint")]
if kp:
    d2 = [v[0] for v in kp]
    d4 = [v[1] for v in kp]
    m2, m4 = statistics.mean(d2), statistics.mean(d4)
    sd4 = statistics.stdev(d4) if len(d4) > 1 else float("nan")
    print(f"\n## Gates (kp_joint n={len(kp)}: D2 {m2:.2f}, D4 {m4:.2f} ± {sd4:.2f})\n")
    print(f"- H1 D4 >= {GREEDY5_D4 + 2:.2f}: {'PASS' if m4 >= GREEDY5_D4 + 2 else 'FAIL'} "
          f"({m4 - GREEDY5_D4:+.2f} vs greedy-5)")
    print(f"- H2 R2 D4 gap {R2_D4 - m4:.2f} <= 6.0: {'PASS' if R2_D4 - m4 <= 6 else 'FAIL'}")
    g2, g4 = R2_D2 - m2, R2_D4 - m4
    print(f"- H3 gap D4 {g4:.2f} <= gap D2 {g2:.2f}: {'PASS' if g4 <= g2 else 'FAIL'}")
    if "t_dfa_joint_s0" in test and "t_kp_joint_s0" in test:
        k, d = test["t_kp_joint_s0"][1], test["t_dfa_joint_s0"][1]
        print(f"- H4 kp_joint s0 D4 {k:.2f} > dfa_joint s0 D4 {d:.2f}: "
              f"{'PASS' if k > d else 'FAIL'} ({k - d:+.2f})")
    if "t_kp_greedy20_s0" in test and "t_kp_joint_s0" in test:
        g = test["t_kp_greedy20_s0"]
        k = test["t_kp_joint_s0"]
        print(f"- Attribution s0 D4: greedy-5 {GREEDY5_D4:.2f} (n=3 mean), greedy-20 {g[1]:.2f}, "
              f"joint-20 {k[1]:.2f}; D2: greedy-20 {g[0]:.2f}, joint-20 {k[0]:.2f}")

greedy = {t.rsplit("_s", 1)[1]: v for t, v in test.items() if "kp_greedy20" in t}
joint = {t.rsplit("_s", 1)[1]: v for t, v in test.items() if t.startswith("t_kp_joint")}
if len(greedy) > 1:
    print("\n## Attribution, paired by seed (x_ runs are post-hoc, not predeclared)\n")
    print("| seed | greedy-20 D2 | joint-20 D2 | greedy-20 D4 | joint-20 D4 | greedy - joint D4 |")
    print("|---|---|---|---|---|---|")
    diffs = []
    for s in sorted(greedy):
        g, j = greedy[s], joint.get(s)
        if j is None:
            continue
        diffs.append(g[1] - j[1])
        print(f"| {s} | {g[0]:.2f} | {j[0]:.2f} | {g[1]:.2f} | {j[1]:.2f} | {g[1] - j[1]:+.2f} |")
    g4 = [v[1] for v in greedy.values()]
    g2 = [v[0] for v in greedy.values()]
    print(f"\ngreedy-20 n={len(g4)}: D2 {statistics.mean(g2):.2f}, D4 {statistics.mean(g4):.2f} "
          f"± {statistics.stdev(g4):.2f}; "
          f"mean paired greedy - joint D4 {statistics.mean(diffs):+.2f}; "
          f"R2 gap D2 {R2_D2 - statistics.mean(g2):.2f}, D4 {R2_D4 - statistics.mean(g4):.2f}")
