"""Tables and gates for docs/experiments/team_cifar_step2d.md (step 2D).

  python scripts/summarise_step2d.py docs/experiments/results/team_cifar_step2d

The root holds ``results/`` (this step), ``ref/`` (step-2B JSONs: ``t_kp_greedy20_s0``,
post-hoc ``x_kp_greedy20_s{1,2}``, ``t_kp_joint_s{0,1,2}``) and ``frozen_P{1,2}.txt``.
"""

import json
import statistics
import sys
from pathlib import Path

R2_D4, R2_D2 = 82.71, 77.72
GREEDY20_D4 = 75.65
root = Path(sys.argv[1])


def load(sub):
    out = {}
    for p in sorted((root / sub).glob("*.json")):
        res = json.loads(p.read_text())
        if res.get("done"):
            out[p.stem] = res
    return out


new, ref = load("results"), load("ref")


def frozen(name):
    p = root / f"frozen_{name}.txt"
    return p.read_text().strip() if p.exists() else None


def row(res, d):
    return next((r for r in res["rows"] if r["depth"] == d and "logreg" in r), None)


def lr(res, d, key="test"):
    r = None if res is None else row(res, d)
    return None if r is None or key not in r["logreg"] else r["logreg"][key]


def shared(res, d, key="val"):
    r = next((r for r in res["rows"] if r["depth"] == d and "shared" in r), None)
    return None if r is None else r["shared"].get(key)


def f2(v):
    return "-" if v is None else f"{v:.2f}"


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f} (n=1)"
    return f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f} (n={len(vals)})"


def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if len(vals) == 3 else None


def acc(res):
    return " / ".join(f"{i['head_train_acc_last_epoch']:.3f}" for i in res.get("layer_info", []))


def cos(res):
    return " / ".join(f"{i['filter_cosine_to_init_mean']:.2f}" for i in res.get("layer_info", []))


def screen(title, cands):
    print(f"## {title}\n")
    print("| candidate | D2 val | D4 val | lam D4 | D4 shared val | local-head train acc L1-L4 |"
          " filter cosine to init L1-L4 |")
    print("|---|---|---|---|---|---|---|")
    for name, res in cands:
        if res is None:
            print(f"| {name} | not run | | | | | |")
            continue
        r4 = row(res, 4)
        print(f"| {name} | {f2(lr(res, 2, 'val'))} | {f2(lr(res, 4, 'val'))} | "
              f"{r4['logreg']['lam'] if r4 else '-'} | {f2(shared(res, 4))} | {acc(res)} | "
              f"{cos(res)} |")
    print()


# ---------------------------------------------------------------- screens
p2, p1 = frozen("P2"), frozen("P1")
screen("Part 2 screen: greedy-20, seed 0, validation", [
    ("pred (step-2B t_kp_greedy20_s0)", ref.get("t_kp_greedy20_s0")),
    ("frozenhead", new.get("s_greedy20_frozenhead_s0")),
    ("predsim (beta 0.99)", new.get("s_greedy20_predsim_s0"))])
print(f"frozen_P2.txt: {p2}\n")
screen("Part 1 screen: joint-20 (pred), seed 0, validation", [
    ("plain joint (step-2B t_kp_joint_s0)", ref.get("t_kp_joint_s0")),
    ("ema tau 0.99", new.get("s_joint_ema0.99_s0")),
    ("ema tau 0.999", new.get("s_joint_ema0.999_s0"))])
print(f"frozen_P1.txt: {p1}\n")

# ---------------------------------------------------------------- n = 3 arms
arms = {
    "kp_greedy20 (pred; step 2B + post-hoc s1-2)":
        [ref.get("t_kp_greedy20_s0"), ref.get("x_kp_greedy20_s1"), ref.get("x_kp_greedy20_s2")],
    "kp_joint 20 ep (pred; step 2B)": [ref.get(f"t_kp_joint_s{s}") for s in range(3)],
}
new_arms = {}
if p2 and p2 != "pred":
    new_arms[f"kp_greedy20_{p2}"] = [new.get(f"t_greedy20_{p2}_s{s}") for s in range(3)]
if p1 and p1 != "none":
    new_arms[f"kp_joint_ema{p1}"] = [new.get(f"t_joint_ema{p1}_s{s}") for s in range(3)]
arms.update(new_arms)

print("## Test (logistic probe, IF)\n")
print("| arm | D2 test | D4 test | R2 gap D2 | R2 gap D4 | growth D2 -> D4 |")
print("|---|---|---|---|---|---|")
for name, runs in arms.items():
    d2 = [lr(r, 2) for r in runs if r]
    d4 = [lr(r, 4) for r in runs if r]
    m2, m4 = mean(d2), mean(d4)
    gaps = ("-", "-", "-") if m2 is None or m4 is None else (
        f"{R2_D2 - m2:.2f}", f"{R2_D4 - m4:.2f}", f"{(R2_D4 - m4) - (R2_D2 - m2):+.2f}")
    print(f"| {name} | {ms(d2)} | {ms(d4)} | {gaps[0]} | {gaps[1]} | {gaps[2]} |")
print()

print("## All runs of this step\n")
print("| run | D2 val | D2 test | D4 val | D4 test | lam D2/D4 | D4 probe train | shared D4 val |"
      " shared test D1-D4 | local-head train acc L1-L4 | train s |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for tag, res in sorted(new.items()):
    r2, r4 = row(res, 2), row(res, 4)
    sh = "/".join(f2(shared(res, d, "test")) for d in range(1, 5)) if res["args"].get("test") \
        else "-"
    lam = f"{r2['logreg']['lam'] if r2 else '-'}/{r4['logreg']['lam'] if r4 else '-'}"
    print(f"| {tag} | {f2(lr(res, 2, 'val'))} | {f2(lr(res, 2))} | {f2(lr(res, 4, 'val'))} | "
          f"{f2(lr(res, 4))} | {lam} | {f2(lr(res, 4, 'train'))} | {f2(shared(res, 4))} | {sh} | "
          f"{acc(res)} | {res.get('train_seconds_this_launch', 0):.0f} |")
print()

# ---------------------------------------------------------------- gates
print("## Gates\n")
best = None
for name, runs in new_arms.items():
    m4 = mean([lr(r, 4) for r in runs if r])
    m2 = mean([lr(r, 2) for r in runs if r])
    if m4 is not None and (best is None or m4 > best[1]):
        best = (name, m4, m2)
if best is None:
    print("No tested (n = 3) new arm: G1-G3 FAIL (not reached).")
else:
    name, m4, m2 = best
    g1 = m4 >= GREEDY20_D4 + 1.0
    g2 = R2_D4 - m4 <= 6.0
    g3 = (R2_D4 - m4) <= (R2_D2 - m2)
    print(f"best new arm: {name} D4 {m4:.2f} D2 {m2:.2f}")
    print(f"G1 D4 >= {GREEDY20_D4 + 1.0:.2f}: {'PASS' if g1 else 'FAIL'} ({m4:.2f})")
    print(f"G2 gap {R2_D4 - m4:.2f} <= 6.0: {'PASS' if g2 else 'FAIL'}")
    print(f"G3 gap D4 {R2_D4 - m4:.2f} <= gap D2 {R2_D2 - m2:.2f}: {'PASS' if g3 else 'FAIL'}")
if p1 and p1 != "none":
    m4 = mean([lr(r, 4) for r in arms[f"kp_joint_ema{p1}"] if r])
    if m4 is None:
        print("G4: EMA tests incomplete")
    else:
        verdict = "PASS" if m4 >= GREEDY20_D4 - 0.5 else "FAIL"
        print(f"G4 EMA joint D4 {m4:.2f} >= {GREEDY20_D4 - 0.5:.2f}: {verdict}")
else:
    print(f"G4: FAIL (frozen_P1 = {p1}; no EMA variant passed its screen)")
