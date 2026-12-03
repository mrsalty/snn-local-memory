"""Aggregate runs/ into docs/experiments/results/team_shd_{runs,summary}.json."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "docs", "experiments", "results")
os.makedirs(OUT, exist_ok=True)

runs = []
for p in sorted(glob.glob(os.path.join(HERE, "runs", "*_s*_lr*.json"))):
    r = json.load(open(p))
    r["file"] = os.path.basename(p)
    r["tag"] = "ep40" if "_ep40_" in p else ""
    runs.append(r)
sel = json.load(open(os.path.join(HERE, "runs", "selection.json")))

summary = {"selection_lr": sel, "arms": {}, "selection_grid": [], "supplementary": []}
for r in runs:
    if r["seed"] == 0 and r["tag"] == "" and r["arm"] != "eprop_sym":
        summary["selection_grid"].append(
            {"arm": r["arm"], "lr": r["lr"], "val_acc": r["val_acc"], "test_acc": r["test_acc"],
             "best_epoch": r["best_epoch"]})
for arm, lr in sel.items():
    rs = [r for r in runs if r["arm"] == arm and r["lr"] == lr and r["tag"] == ""]
    rs.sort(key=lambda r: r["seed"])
    if not rs:
        summary["arms"][arm] = {"lr": lr, "status": "not run (compute unavailable)"}
        continue
    te = np.array([r["test_acc"] for r in rs])
    va = np.array([r["val_acc"] for r in rs])
    c = rs[0]["cost"]
    ev = [r["cost"].get("synaptic_events_per_sample") for r in rs]
    s = {"lr": lr, "seeds": [r["seed"] for r in rs], "params": rs[0]["params"],
         "val_acc_seed0": rs[0]["val_acc"], "val_acc_mean": va.mean(), "val_acc_sd": va.std(ddof=1) if len(va) > 1 else None,
         "test_acc": te.tolist(), "test_acc_mean": te.mean(), "test_acc_sd": te.std(ddof=1) if len(te) > 1 else None,
         "best_epochs": [r["best_epoch"] for r in rs],
         "train_memory_bytes_per_sample": rs[0]["train_memory"]["bytes_per_sample"],
         "train_memory_method": rs[0]["train_memory"]["method"],
         "train_time_s_mean": float(np.mean([r["train_time_s"] for r in rs]))}
    if "dense_macs_per_sample" in c:
        s["dense_macs_per_sample"] = c["dense_macs_per_sample"]
    else:
        s["synaptic_events_per_sample_mean"] = float(np.mean(ev))
        s["hidden_rate_per_neuron_per_step_mean"] = float(np.mean(
            [r["cost"]["hidden_rate_per_neuron_per_step"] for r in rs]))
        s["input_spikes_per_sample"] = c["input_spikes_per_sample"]
    fa = [r["history"][-1].get("fb_alignment_cos") for r in rs]
    if fa[0] is not None:
        s["final_feedback_alignment_cos"] = fa
    summary["arms"][arm] = s
for r in runs:
    if r["arm"] == "eprop_sym" or r["tag"]:
        summary["supplementary"].append(
            {"arm": r["arm"] + ("_" + r["tag"] if r["tag"] else ""), "seed": r["seed"], "lr": r["lr"],
             "epochs": r["epochs"], "val_acc": r["val_acc"], "test_acc": r["test_acc"],
             "best_epoch": r["best_epoch"]})

A = {k: v for k, v in summary["arms"].items() if "test_acc" in v}
summary["complete_seeds"] = {k: v["seeds"] for k, v in A.items()}
if all(k in A for k in ("gru", "bptt", "eprop_kp")):
    g, b, k = A["gru"]["test_acc_mean"], A["bptt"]["test_acc_mean"], A["eprop_kp"]["test_acc_mean"]
    mem_ratio = A["eprop_kp"]["train_memory_bytes_per_sample"] / A["gru"]["train_memory_bytes_per_sample"]
    summary["decision"] = {
        "eprop_kp_minus_gru_pts": 100 * (k - g), "eprop_kp_minus_bptt_pts": 100 * (k - b),
        "eprop_mem_over_gru_mem": mem_ratio,
        "eprop_mem_over_bptt_mem": A["eprop_kp"]["train_memory_bytes_per_sample"]
        / A["bptt"]["train_memory_bytes_per_sample"],
        "pass": bool(k >= g - 0.03 and mem_ratio < 0.5),
        "kill": bool(k < b - 0.08 and k < g)}

json.dump(runs, open(os.path.join(OUT, "team_shd_runs.json"), "w"), indent=1, default=float)
json.dump(summary, open(os.path.join(OUT, "team_shd_summary.json"), "w"), indent=1, default=float)
print(json.dumps({a: (round(s["test_acc_mean"], 4), s["test_acc_sd"]) for a, s in A.items()}))
print(json.dumps(summary.get("decision"), indent=1))
