"""Development-seed pilot: sweep the homeostatic E→E L1 budget for experiment 002.

Screens ``ee_l1_target_mv`` on *development* seeds only (default 0–4, never the
held-out seeds 100–119). For each budget it runs the reference v2 arms and prints
the ``hebbian_scaled`` metrics alongside the fixed unscaled-hebbian and no-update
baselines. Interpret the sweep to pick a candidate regime, then confirm it on the
held-out seeds; do not choose the best-looking value against reconstruction scores.

    .venv/bin/python scripts/run_homeostatic_pilot.py --targets 20 40 80 120 200 --workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path


def _run_seed(seed: int, target_mv: float, base: Path) -> int:
    """Run one (seed, budget) cell in a subprocess, returning its exit code."""

    output = base / f"target-{target_mv:g}"
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "snn.experiment",
        "--seed",
        str(seed),
        "--homeostatic-scaling",
        "--ee-l1-target-mv",
        str(target_mv),
        "--output",
        str(output),
    ]
    with (output / f"seed-{seed}.log").open("w") as log:
        return subprocess.run(command, stdout=log, check=False).returncode


def _read_results(directory: Path) -> list[dict]:
    paths = sorted(directory.glob("seed-*-summary.json"))
    if not paths:
        raise FileNotFoundError(f"no seed-*-summary.json under {directory}")
    return [json.loads(path.read_text())["result"] for path in paths]


def _arm_means(results: list[dict]) -> dict[str, dict[str, float]]:
    """Average primary-window metrics per arm over the loaded seed summaries."""

    def mean(values) -> float:
        values = list(values)
        return sum(values) / len(values)

    means: dict[str, dict[str, float]] = {}
    for arm in ("hebbian_scaled", "hebbian", "no_update"):
        summaries = [result["summaries"][arm] for result in results]
        training = [result["training"][arm] for result in results]
        records = [
            rec for result in results for rec in result["records"] if rec["condition"] == arm
        ]
        means[arm] = {
            "recovery": mean(s["primary_recovery"] for s in summaries),
            "fpr": mean(s["primary_fpr"] for s in summaries),
            "f1": mean(s["primary_f1"] for s in summaries),
            "mean_e_hz": mean(s["mean_exc_rate_hz"] for s in summaries),
            "max_window_hz": mean(t["max_exc_window_rate_hz"] for t in training),
            "up_frac": mean(t["ee_weight_at_upper_fraction"] for t in training),
            "active_features": mean(rec["primary"]["active_features"] for rec in records),
        }
    return means


def _fixed_baseline_lines(means: dict[str, dict[str, float]]) -> tuple[str, str]:
    def line(arm: str) -> str:
        m = means[arm]
        return (
            f"  {arm:<16s} rec={m['recovery']:.2f} fpr={m['fpr']:.2f} f1={m['f1']:.2f} "
            f"exc={m['mean_e_hz']:5.1f} maxwin={m['max_window_hz']:5.1f} up={m['up_frac']:.2f} "
            f"active={m['active_features']:.1f}"
        )

    return line("hebbian"), line("no_update")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep ee_l1_target_mv on development seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--targets", type=float, nargs="+", default=[20.0, 40.0, 80.0, 120.0, 200.0]
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment-002-pilot"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_run_seed, seed, target, args.output): (target, seed)
            for target in args.targets
            for seed in args.seeds
        }
        for future in concurrent.futures.as_completed(futures):
            target, seed = futures[future]
            if future.result() != 0:
                print(f"failed target={target} seed={seed}", file=sys.stderr)
                raise SystemExit(1)

    baseline = _arm_means(_read_results(args.output / f"target-{args.targets[0]:g}"))
    hebbian_line, no_update_line = _fixed_baseline_lines(baseline)
    print(f"development seeds: {args.seeds}")
    print("fixed baselines (independent of ee_l1_target_mv):")
    print(hebbian_line)
    print(no_update_line)
    print()
    print("hebbian_scaled vs ee_l1_target_mv:")
    print(
        f"  {'target':>7s} {'rec':>5s} {'fpr':>5s} {'f1':>5s} "
        f"{'exc':>6s} {'maxwin':>7s} {'up':>5s} {'active':>6s}"
    )
    for target in args.targets:
        means = _arm_means(_read_results(args.output / f"target-{target:g}"))["hebbian_scaled"]
        print(
            f"  {target:7g} {means['recovery']:5.2f} {means['fpr']:5.2f} {means['f1']:5.2f} "
            f"{means['mean_e_hz']:6.1f} {means['max_window_hz']:7.1f} "
            f"{means['up_frac']:5.2f} {means['active_features']:6.1f}"
        )
    print()
    print("Interpret carefully: choose one candidate budget, then confirm on seeds 100-119.")


if __name__ == "__main__":
    main()
