"""Controls table for the CIFAR local ladder: sampled / KP / DFA / kp_shuffled at D=1..4.

Test mean +- sd over seeds (IF and analog encodings of IF-trained weights) and paired
per-seed differences KP-DFA, DFA-shuffled, shuffled-sampled. Readout = shared
softmax-delta readout over all layers pooled to min(4, side).
Usage: python scripts/controls_table_local_ladder.py runs/cifar
"""
import glob
import json
import statistics as st
import sys

O = sys.argv[1] if len(sys.argv) > 1 else "runs/cifar"
rows = []
for f in sorted(glob.glob(f"{O}/c_[ab]_seed*.json")):
    rows += json.load(open(f))["rows"]
T = {(r["arm"], r["depth"], r["mode"], r["seed"]): r["test"] for r in rows}
V = {(r["arm"], r["depth"], r["mode"], r["seed"]): r["val"] for r in rows}
ARMS = ["sampled", "kp", "dfa", "kp_shuffled"]


def ms(xs):
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:.2f} (n=1)"
    return f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f} (n={len(xs)})"


for mode in ("if", "analog"):
    print(f"\n### test %, {mode} encoding (IF-trained weights)\n")
    print("| D | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
    for d in range(1, 5):
        cells = [ms([T[k] for k in sorted(T) if k[:3] == (a, d, mode)]) for a in ARMS]
        print(f"| {d} | " + " | ".join(cells) + " |")
    print(f"\nval seed 0 ({mode}): " + "; ".join(
        f"{a} " + "/".join(f"{V.get((a, d, mode, 0), float('nan')):.2f}" for d in range(1, 5))
        for a in ARMS))
    print(f"\n### paired test differences, {mode} (per seed s0, s1, s2; mean)\n")
    print("| D | KP − DFA | DFA − shuffled | shuffled − sampled | KP − shuffled |\n|---|---|---|---|---|")
    for d in range(1, 5):
        out = []
        for a, b in (("kp", "dfa"), ("dfa", "kp_shuffled"), ("kp_shuffled", "sampled"),
                     ("kp", "kp_shuffled")):
            ds = [T[(a, d, mode, s)] - T[(b, d, mode, s)] for s in (0, 1, 2)
                  if (a, d, mode, s) in T and (b, d, mode, s) in T]
            if not ds:
                out.append("-")
                continue
            sign = "".join("+" if x > 0 else ("−" if x < 0 else "0") for x in ds)
            out.append(", ".join(f"{x:+.2f}" for x in ds) + f"; mean {st.mean(ds):+.2f} [{sign}]")
        print(f"| {d} | " + " | ".join(out) + " |")
