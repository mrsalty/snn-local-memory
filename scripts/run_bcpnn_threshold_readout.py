"""Experiment 013: cardinality-free read-out vs the rank read-out.

The 011/012 model supplies the pattern cardinality ``readout_k``.  This sweeps a
single threshold that needs no cardinality, freezes it, and confirms against the
rank read-out on a fresh seed range.

    .venv/bin/python scripts/run_bcpnn_threshold_readout.py            # screen, seeds 0-4
    .venv/bin/python scripts/run_bcpnn_threshold_readout.py --confirm  # seeds 500-519
"""

import json
import sys
from dataclasses import replace
from itertools import combinations

import torch

from snn.bcpnn_sparse import BCPNNSparseParameters, fit, recall

N_FEATURES = 16
COUNTS = (16, 32, 64)
SCREEN_SEEDS = (0, 1, 2, 3, 4)
CONFIRM_SEEDS = tuple(range(500, 520))
THRESHOLDS = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)
FROZEN_THRESHOLD = -1.0
BASE = BCPNNSparseParameters(n_hidden=256)
VARIANTS = {f"threshold {value:+.0f}": value for value in THRESHOLDS}
VARIANTS["rank k=4"] = "rank"


def arbitrary(count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.stack(
        [torch.randperm(N_FEATURES, generator=generator)[:4].sort().values for _ in range(count)]
    )


def unambiguous_cues(patterns: torch.Tensor) -> list[tuple[int, torch.Tensor]]:
    owners: dict[tuple[int, ...], list[int]] = {}
    for pattern_id, pattern in enumerate(patterns):
        for pair in combinations(pattern.tolist(), 2):
            owners.setdefault(pair, []).append(pattern_id)
    return [
        (pattern_id, torch.tensor(list(pair), dtype=torch.int64))
        for pair, ids in owners.items()
        if len(ids) == 1
        for pattern_id in ids
    ]


def evaluate(memory, patterns: torch.Tensor, variant, k: int, seed: int) -> tuple[float, float]:
    if variant == "rank":
        parameters = replace(BASE, readout_mode="rank", readout_k=k)
    else:
        parameters = replace(BASE, readout_mode="threshold", readout_threshold=variant)
    exact = size = 0
    cues = unambiguous_cues(patterns)
    for pattern_id, cue in cues:
        withheld = set(cue.tolist())
        predicted = set(recall(memory, cue, parameters=parameters, seed=seed).tolist())
        expected = set(patterns[pattern_id].tolist())
        exact += int((predicted - withheld) == (expected - withheld))
        size += len(predicted - withheld)
    return exact / max(len(cues), 1), size / max(len(cues), 1)


def run(seeds, variants) -> dict[str, float]:
    totals: dict[str, list[float]] = {name: [0.0, 0.0, 0] for name in variants}
    for count in COUNTS:
        for seed in seeds:
            patterns = arbitrary(count, seed)
            memory = fit(patterns, parameters=BASE, seed=seed)
            for name, variant in variants.items():
                accuracy, size = evaluate(memory, patterns, variant, 4, seed)
                totals[name][0] += accuracy
                totals[name][1] += size
                totals[name][2] += 1
    return {
        name: {
            "exact": values[0] / values[2],
            "mean_free_size": values[1] / values[2],
        }
        for name, values in totals.items()
    }


if __name__ == "__main__":
    if "--confirm" in sys.argv[1:]:
        variants = {
            "rank k=4": "rank",
            f"threshold {FROZEN_THRESHOLD:+.0f}": FROZEN_THRESHOLD,
        }
        report = run(CONFIRM_SEEDS, variants)
        print(f"{'readout':<16} {'exact':>7} {'mean_free_size':>15}")
        for name, row in report.items():
            print(f"{name:<16} {row['exact']:>7.3f} {row['mean_free_size']:>15.2f}")
        print()
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        report = run(SCREEN_SEEDS, VARIANTS)
        print(f"{'readout':<16} {'exact':>7} {'mean_free_size':>15}")
        for name, row in report.items():
            print(f"{name:<16} {row['exact']:>7.3f} {row['mean_free_size']:>15.2f}")
        print()
        print(json.dumps(report, indent=2, sort_keys=True))
