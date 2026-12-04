"""Summarise outputs/cifar_ceiling/results.jsonl into the gap table vs KP.

Writes docs/experiments/results/team_cifar_backprop_ceilings_{rows,summary}.json and
prints a markdown table.
"""

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "cifar_ceiling" / "results.jsonl"
DST = ROOT / "docs" / "experiments" / "results"
# KP local ladder, IF T=4, shared readout, test mean over seeds 0-2 (team_cifar_local_ladder.md)
KP = {1: 62.67, 2: 66.17, 3: 69.13, 4: 70.98}
# previous short-budget references (n=1): R1 IF shared, R2 shared, R2 own head
R1_OLD = {1: 60.96, 2: 61.20, 3: 58.15, 4: None}
R2_OLD = {1: 61.60, 2: 68.43, 3: 71.83, 4: 73.93}
R2_OLD_HEAD = {1: 63.80, 2: 73.35, 3: 77.94, 4: 78.67}


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": round(st.mean(vals), 2),
            "sd": round(st.stdev(vals), 2) if len(vals) > 1 else None, "n": len(vals),
            "values": vals}


def fmt(a):
    if a is None:
        return "—"
    sd = f" ± {a['sd']:.2f}" if a["sd"] is not None else ""
    return f"{a['mean']:.2f}{sd} (n={a['n']})"


def main() -> None:
    rows = [json.loads(line) for line in open(SRC)]
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "team_cifar_backprop_ceilings_rows.json").write_text(json.dumps(rows, indent=1))
    screen = [r for r in rows if r["val_only"]]
    sel = (ROOT / "outputs" / "cifar_ceiling" / "selected_lr.txt")
    sel_lr = float(sel.read_text().split("lr=")[1]) if sel.exists() else None
    conf = [r for r in rows if not r["val_only"]]
    summary = {"screen": [
        {"lr": r["lr"], "val_if_shared": r["if"]["val"], "val_analog_shared": r["analog"]["val"],
         "val_head": r["head_val"], "train_time_s": r["train_time_s"]} for r in screen],
        "selected_r1p_lr": sel_lr, "cells": {}}
    lines = ["| D | KP (IF, shared) | R1' IF shared | R1' analog shared | R1' own head | "
             "R2-long shared | R2-long own head | R1'-KP shared | R1' head-KP | "
             "R2long-KP shared | R2long head-KP | R2long-R1' shared |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in range(1, 5):
        r1 = [r for r in conf if r["arm"].startswith("R1prime") and r["depth"] == d
              and r["lr"] == sel_lr]
        r2 = [r for r in conf if r["arm"].startswith("R2long") and r["depth"] == d]
        c = {
            "r1p_if_test": agg([r["if"]["test"] for r in r1]),
            "r1p_analog_test": agg([r["analog"]["test"] for r in r1]),
            "r1p_head_test": agg([r["head_test"] for r in r1]),
            "r1p_if_val": agg([r["if"]["val"] for r in r1]),
            "r2_test": agg([r["analog"]["test"] for r in r2]),
            "r2_head_test": agg([r["head_test"] for r in r2]),
            "r2_val": agg([r["analog"]["val"] for r in r2]),
            "kp_test_mean": KP[d], "r1_old_if_test": R1_OLD[d],
            "r2_old_test": R2_OLD[d], "r2_old_head_test": R2_OLD_HEAD[d],
        }

        def diff(a, b):
            return None if a is None or b is None else round(a["mean"] - b, 2)

        c["r1p_minus_kp"] = diff(c["r1p_if_test"], KP[d])
        c["r1p_head_minus_kp"] = diff(c["r1p_head_test"], KP[d])
        c["r2_minus_kp"] = diff(c["r2_test"], KP[d])
        c["r2_head_minus_kp"] = diff(c["r2_head_test"], KP[d])
        c["r2_minus_r1p"] = (None if c["r2_test"] is None or c["r1p_if_test"] is None
                             else round(c["r2_test"]["mean"] - c["r1p_if_test"]["mean"], 2))
        summary["cells"][d] = c
        g = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
        lines.append(
            f"| {d} | {KP[d]:.2f} | {fmt(c['r1p_if_test'])} | {fmt(c['r1p_analog_test'])} | "
            f"{fmt(c['r1p_head_test'])} | {fmt(c['r2_test'])} | {fmt(c['r2_head_test'])} | "
            f"{g(c['r1p_minus_kp'])} | {g(c['r1p_head_minus_kp'])} | {g(c['r2_minus_kp'])} | "
            f"{g(c['r2_head_minus_kp'])} | {g(c['r2_minus_r1p'])} |")
    (DST / "team_cifar_backprop_ceilings_summary.json").write_text(json.dumps(summary, indent=1))
    print("screen:", json.dumps(summary["screen"], indent=1), "selected", sel_lr)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
