"""Tables and gates for docs/experiments/team_cifar_joint_fix.md (step 2C).

  python scripts/summarise_joint_fix.py docs/experiments/results/team_cifar_joint_fix

The root holds ``results/`` (this step), ``ref2b/`` (step-2B JSONs, incl. the post-hoc
``x_kp_greedy20_s{1,2}``), ``ref2a/`` (step-2A JSONs) and ``frozen_{B,C,D}.txt``.
"""

import json
import statistics
import sys
from pathlib import Path

R2_D4, R2_D2 = 82.71, 77.72
root = Path(sys.argv[1])


def load(sub):
    return {p.stem: json.loads(p.read_text()) for p in sorted((root / sub).glob("*.json"))
            if json.loads(p.read_text()).get("done")}


new, ref2b, ref2a = load("results"), load("ref2b"), load("ref2a")


def frozen(name):
    p = root / f"frozen_{name}.txt"
    return p.read_text().strip() if p.exists() else None


def lr(res, d, key="test"):
    r = next((r for r in res["rows"] if r["depth"] == d and "logreg" in r), None)
    return None if r is None else r["logreg"][key]


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f} (n=1)"
    return f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f} (n={len(vals)})"


def mean(vals):
    return statistics.mean(vals) if vals else None


def acc(res):
    return " / ".join(f"{i['head_train_acc_last_epoch']:.3f}" for i in res.get("layer_info", []))


# ---------------------------------------------------------------- Part A
print("## A. Step-2A weights, same wide-grid probe (test, IF)\n")
print("| arm | D2 old grid | D2 wide grid | D4 old grid | D4 wide grid | lam D2 / D4 (wide) |")
print("|---|---|---|---|---|---|")
for arm in ("kp_std", "dfa_std", "sampled_std"):
    olds = [ref2a.get(f"c_{arm}_if_s{s}") for s in range(3)]
    news = [new.get(f"a_{arm}_if_s{s}") for s in range(3)]
    o2 = [lr(r, 2) for r in olds if r]
    o4 = [lr(r, 4) for r in olds if r]
    n2 = [lr(r, 2) for r in news if r]
    n4 = [lr(r, 4) for r in news if r]
    lams = ", ".join(f"{lr(r, 2, 'lam'):g}/{lr(r, 4, 'lam'):g}" for r in news if r)
    print(f"| {arm} | {ms(o2)} | {ms(n2)} | {ms(o4)} | {ms(n4)} | {lams} |")
print("\nPer seed (wide grid, test D2 / D4): " + "; ".join(
    f"{t} {lr(r, 2):.2f} / {lr(r, 4):.2f}" for t, r in new.items() if t.startswith("a_")))

# ---------------------------------------------------------------- screens
print("\n## Validation screens (seed 0, 20 epochs, IF)\n")
print("| run | arm | variant | head | eta | D2 logreg val | D4 logreg val | lam D4 | "
      "D4 shared val | local-head train acc L1-L4 | train min |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
screen = {"t_kp_joint_s0 (2B)": ref2b.get("t_kp_joint_s0"),
          "t_dfa_joint_s0 (2B)": ref2b.get("t_dfa_joint_s0")}
screen.update({t: r for t, r in new.items() if t.startswith("s_")})
for tag, res in screen.items():
    if res is None:
        continue
    a = res["args"]
    sh = next((r["shared"]["val"] for r in res["rows"] if r["depth"] == 4 and "shared" in r),
              None)
    head = "2-layer" if a.get("head2") else "1-layer"
    print(f"| {tag} | {a['arm']} | {a.get('variant', 'none')} | {head} | {a['eta']:g} | "
          f"{lr(res, 2, 'val'):.2f} | {lr(res, 4, 'val'):.2f} | {lr(res, 4, 'lam'):g} | "
          f"{sh:.2f} | {acc(res)} | {res['train_seconds_this_launch'] / 60:.0f} |")
print(f"\nFrozen: B variant = {frozen('B')}; C head = {frozen('C')}; D dfa eta = {frozen('D')}")

# ---------------------------------------------------------------- test runs
print("\n## Test runs (IF)\n")
print("| run | D2 val | D2 test | D4 val | D4 test | lam D2/D4 | D4 probe train | "
      "shared test D1-D4 | local-head train acc L1-L4 |")
print("|---|---|---|---|---|---|---|---|---|")
tests = {f"{t} (2B)": r for t, r in ref2b.items() if t.startswith(("t_", "x_"))}
tests.update({t: r for t, r in new.items() if t.startswith("t_")})
for tag, res in tests.items():
    sh = "/".join(f"{r['shared']['test']:.2f}" for r in res["rows"] if "shared" in r)
    print(f"| {tag} | {lr(res, 2, 'val'):.2f} | {lr(res, 2):.2f} | {lr(res, 4, 'val'):.2f} | "
          f"{lr(res, 4):.2f} | {lr(res, 2, 'lam'):g}/{lr(res, 4, 'lam'):g} | "
          f"{lr(res, 4, 'train'):.2f} | {sh} | {acc(res)} |")

# ---------------------------------------------------------------- arms
V, H, E = frozen("B"), frozen("C"), frozen("D")


def arm_runs(prefix_new=None, ref_tags=()):
    runs = {}
    for s in range(3):
        for t in ref_tags:
            if t.format(s=s) in ref2b:
                runs[s] = ref2b[t.format(s=s)]
        if prefix_new and f"{prefix_new}_s{s}" in new:
            runs[s] = new[f"{prefix_new}_s{s}"]
    return runs


arms = {
    "kp_joint (2B, none, 1-layer head)": arm_runs(ref_tags=("t_kp_joint_s{s}",)),
    "kp_greedy20 (2B s0 + post-hoc s1-2)": arm_runs(
        ref_tags=("t_kp_greedy20_s{s}", "x_kp_greedy20_s{s}")),
}
if V and V != "none":
    arms[f"kp_joint {V} (B frozen)"] = arm_runs(f"t_kp_joint_{V}")
if H == "head2":
    arms[f"kp_joint {V} + 2-layer head (C frozen)"] = arm_runs(f"t_kp_joint_{V}_head2")
if E:
    arms[f"dfa_joint eta {E} (D frozen)"] = (
        arm_runs(f"t_dfa_joint_eta{E}", ("t_dfa_joint_s{s}",) if E == "0.03" else ()))
arms["kp_greedy20 + 2-layer head (descriptive)"] = arm_runs("t_kp_greedy20_head2")
step2a_kp = [new.get(f"a_kp_std_if_s{s}") for s in range(3)]
arms["kp_std greedy-5 (2A, wide-grid re-probe)"] = {s: r for s, r in enumerate(step2a_kp) if r}

print("\n## Arms (test, logistic probe, IF)\n")
print("| arm | D2 | D4 | R2 gap D2 | R2 gap D4 | gap growth D2->D4 |")
print("|---|---|---|---|---|---|")
summary = {}
for name, runs in arms.items():
    if not runs:
        continue
    d2 = [lr(r, 2) for r in runs.values()]
    d4 = [lr(r, 4) for r in runs.values()]
    m2, m4 = mean(d2), mean(d4)
    summary[name] = (runs, m2, m4, len(d4))
    print(f"| {name} | {ms(d2)} | {ms(d4)} | {R2_D2 - m2:.2f} | {R2_D4 - m4:.2f} | "
          f"{(R2_D4 - m4) - (R2_D2 - m2):+.2f} |")

# ---------------------------------------------------------------- gates
if V is None:
    sys.exit(0)
joint_name = (f"kp_joint {V} + 2-layer head (C frozen)" if H == "head2" else
              (f"kp_joint {V} (B frozen)" if V != "none" else "kp_joint (2B, none, 1-layer head)"))
greedy_name = "kp_greedy20 (2B s0 + post-hoc s1-2)"
print(f"\n## Gates (frozen joint configuration = {joint_name})\n")
if joint_name in summary and greedy_name in summary:
    _, j2, j4, jn = summary[joint_name]
    _, g2, g4, gn = summary[greedy_name]
    print(f"- G1 joint D4 {j4:.2f} (n={jn}) >= greedy-20 D4 {g4:.2f} (n={gn}) - 0.5 = "
          f"{g4 - 0.5:.2f}: {'PASS' if j4 >= g4 - 0.5 else 'FAIL'} ({j4 - g4:+.2f})")
    cands = [(n, summary[n]) for n in (joint_name, greedy_name) if summary[n][3] == 3]
    if cands:
        bn, (_, b2, b4, _) = max(cands, key=lambda c: c[1][2])
        print(f"- G2 best local (n=3) = {bn}: R2 gap D4 {R2_D4 - b4:.2f} <= 6.0: "
              f"{'PASS' if R2_D4 - b4 <= 6 else 'FAIL'}")
        print(f"- G3 same arm: gap D4 {R2_D4 - b4:.2f} <= gap D2 {R2_D2 - b2:.2f}: "
              f"{'PASS' if R2_D4 - b4 <= R2_D2 - b2 else 'FAIL'}")
        for n, (_, m2, m4, k) in summary.items():
            if k == 3:
                g = (R2_D4 - m4) - (R2_D2 - m2)
                print(f"  - G3 for {n}: growth {g:+.2f} -> {'PASS' if g <= 0 else 'FAIL'}")
dfa_name = f"dfa_joint eta {E} (D frozen)"
if E and dfa_name in summary and joint_name in summary:
    jr, dr = summary[joint_name][0], summary[dfa_name][0]
    pairs = {s: lr(jr[s], 4) - lr(dr[s], 4) for s in jr if s in dr}
    print(f"- G4 joint D4 {summary[joint_name][2]:.2f} vs tuned DFA D4 "
          f"{summary[dfa_name][2]:.2f} (n={summary[dfa_name][3]}); paired per seed "
          f"{ {s: round(v, 2) for s, v in pairs.items()} }: "
          f"{'PASS' if pairs and all(v > 0 for v in pairs.values()) else 'FAIL'}")
if greedy_name in summary and "kp_joint (2B, none, 1-layer head)" in summary:
    gr, jr = summary[greedy_name][0], summary["kp_joint (2B, none, 1-layer head)"][0]
    diffs = {s: round(lr(gr[s], 4) - lr(jr[s], 4), 2) for s in gr if s in jr}
    print(f"- Attribution: greedy-20 - joint (step 2B) D4 per seed {diffs}")
