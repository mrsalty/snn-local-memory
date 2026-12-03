"""Summarise runs/cifar/*.json into markdown tables + a combined JSON."""
import glob
import json
import statistics as st
import sys
from collections import defaultdict

O = sys.argv[1] if len(sys.argv) > 1 else "runs/cifar"
rows = []
for f in sorted(glob.glob(f"{O}/[cs]*.json")):
    if f.endswith("summary_all.json"):
        continue
    for r in json.load(open(f))["rows"]:
        r["file"] = f.split("/")[-1]
        rows.append(r)

conf = [r for r in rows if r["file"].startswith("c_")]
g = defaultdict(list)
for r in conf:
    g[(r["arm"], r["depth"], r["mode"])].append(r)


def ms(xs):
    if not xs:
        return "–"
    if len(xs) > 1:
        return f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f} (n={len(xs)})"
    return f"{xs[0]:.2f} (n=1)"


out = [
    "| arm | D | val s0 IF | test IF mean±sd | val s0 analog-enc | test analog-enc mean±sd "
    "| IF−analog test | feature spikes/img | syn. events/img | conv params | train s seed 0 (to D) |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
summary = {}
for arm in ["exact", "kp", "dfa", "kp_shuffled", "sampled"]:
    for d in range(1, 5):
        a, b = g.get((arm, d, "if"), []), g.get((arm, d, "analog"), [])
        if not a:
            continue
        v0 = [r["val"] for r in a if r["seed"] == 0]
        va0 = [r["val"] for r in b if r["seed"] == 0]
        ti, ta = [r["test"] for r in a], [r["test"] for r in b]
        diff = [x["test"] - y["test"] for x in a for y in b if x["seed"] == y["seed"]]
        r0 = a[0]
        summary[f"{arm}_D{d}"] = {
            "test_if": ti, "test_analog": ta, "val0_if": v0, "val0_analog": va0,
            "seeds": [r["seed"] for r in a],
            "feature_spikes_per_image": r0["feature_spikes_per_image"],
            "input_spikes_per_image": r0["input_spikes_per_image"],
            "synaptic_events_per_image": r0["synaptic_events_per_image"],
            "conv_params": r0["conv_params"], "readout_params": r0["readout_params"],
        }
        out.append(
            f"| {arm} | {d} | {v0[0] if v0 else float('nan'):.2f} | {ms(ti)} | "
            f"{va0[0] if va0 else float('nan'):.2f} | {ms(ta)} | "
            f"{st.mean(diff) if diff else float('nan'):+.2f} | "
            f"{r0['feature_spikes_per_image']:.0f} | {r0['synaptic_events_per_image']:.3g} | "
            f"{r0['conv_params']} | {a[0]['train_seconds_to_depth']:.0f} |"
        )
print("\n".join(out))
print("\n| file | arm | D | val | test |\n|---|---|---|---|---|")
for r in rows:
    if r["file"].startswith("s"):
        print(
            f"| {r['file']} | {r['arm']} | {r['depth']} | {r['val']:.2f} | "
            f"{r.get('test', float('nan')):.2f} |"
        )
try:
    k, s, e = (st.mean(summary[f"{a}_D1"]["test_if"]) for a in ("kp", "sampled", "exact"))
    print(
        f"\nG1 (IF test means): (KP−sampled)/(exact−sampled) = ({k:.2f}−{s:.2f})/"
        f"({e:.2f}−{s:.2f}) = {(k - s) / (e - s):.2f}"
    )
    v = [summary[f"{a}_D1"]["val0_if"][0] for a in ("kp", "sampled", "exact")]
    print(f"   val seed 0 IF: = {(v[0] - v[1]) / (v[2] - v[1]):.2f}")
except Exception as ex:  # noqa: BLE001
    print("G1 pending:", ex)
with open(f"{O}/summary_all.json", "w") as handle:
    json.dump({"summary": summary, "rows": rows}, handle, indent=1)
