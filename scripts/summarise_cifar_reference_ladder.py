"""Summarise outputs/cifar_ref/results.jsonl into a markdown table + JSON.

Usage: summarise_cifar_reference_ladder.py LR_WTA WD_WTA LR_CNN WD_CNN
Only rows of the frozen configs (and the no-tuning local arms) are summarised.
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in open(ROOT / "outputs/cifar_ref/results.jsonl")]
lr_w, wd_w, lr_c, wd_c = map(float, sys.argv[1:5])


def frozen(r):
    if r["arm"] == "R1_bp_wta":
        return r["lr"] == lr_w and r["wd"] == wd_w
    if r["arm"] == "R2_cnn":
        return r["lr"] == lr_c and r["wd"] == wd_c
    return True


# key (arm, depth, seed) -> merged dict
cell = defaultdict(dict)
for r in rows:
    if not frozen(r):
        continue
    key = (r["arm"], r["depth"], r["seed"])
    for k, v in r.items():  # later rows win; per-mode dicts are merged
        if k in ("analog", "if") and k in cell[key]:
            cell[key][k] = {**cell[key][k], **v}
        else:
            cell[key][k] = v


def ms(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0), len(values)


def fmt(m, s, n):
    return "—" if m is None else f"{m:.2f} ± {s:.2f} (n={n})"


arms = ["R1_bp_wta", "R2_cnn", "R3_random", "R3_sampled", "R4_instar"]
summary = []
lines = [
    "| arm | D | val s0 analog | val s0 IF | test s0 analog | test IF (or R2 analog) mean ± sd | "
    "head test mean (R1/R2) | net params | feature spikes/img | syn. events/img | train time s |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for arm in arms:
    for d in range(1, 5):
        seeds = {s: cell.get((arm, d, s)) for s in range(3)}
        if not any(seeds.values()):
            continue
        s0 = seeds[0] or {}
        prim = "analog" if arm == "R2_cnn" else "if"
        tests = [c[prim].get("test") for c in seeds.values() if c and prim in c]
        heads = [c.get("head_test") for c in seeds.values() if c]
        m, s, n = ms(tests)
        hm, hs, hn = ms(heads)
        stats = None
        if "if" in s0:
            stats = s0["if"].get("stats_test") or s0["if"].get("stats_train")
        spikes = events = None
        if stats:
            spikes = stats.get("feature_spikes_per_image")
            events = stats.get("synaptic_events_per_image")
        ttime = s0.get("train_time_s") or s0.get("learn_time_all4_s")
        entry = {
            "arm": arm, "depth": d,
            "val_s0_analog": s0.get("analog", {}).get("val"),
            "val_s0_if": s0.get("if", {}).get("val"),
            "test_s0_analog": s0.get("analog", {}).get("test"),
            "test_s0_if": s0.get("if", {}).get("test"),
            "test_primary_mode": prim, "test_per_seed": tests,
            "test_mean": m, "test_sd": s, "head_test_mean": hm,
            "params_net": s0.get("params_net"), "readout_params": s0.get("readout_params"),
            "feature_spikes_per_image": spikes, "synaptic_events_per_image": events,
            "train_time_s_seed0": ttime,
        }
        summary.append(entry)

        def f(x, p=2):
            return "—" if x is None else f"{x:.{p}f}"

        lines.append(
            f"| {arm} | {d} | {f(entry['val_s0_analog'])} | {f(entry['val_s0_if'])} | "
            f"{f(entry['test_s0_analog'])} | {fmt(m, s, n)} | {f(hm)} | "
            f"{entry['params_net']} | {f(spikes, 0)} | "
            f"{'—' if events is None else f'{events / 1e6:.1f}M'} | {f(ttime, 0)} |"
        )
print("\n".join(lines))
out = ROOT / "docs/experiments/results/team_cifar_reference_ladder_summary.json"
json.dump({"frozen": {"R1": [lr_w, wd_w], "R2": [lr_c, wd_c]}, "rows": summary},
          open(out, "w"), indent=1)
