"""Experiment 010: is the hidden population task-shaped by its module partition?

Tests the two assumptions that both the data generator and the 009 model shared:
the specific diagonal partition, and the one-active-feature-per-module code.
"""

import json
from itertools import combinations

import torch

from snn.bcpnn_hidden import BCPNNHiddenParameters, fit, recall
from snn.bcpnn_spiking import grid_module_partition

N_FEATURES = 16
N_MODULES = 4
MODULE_SIZE = 4
COUNTS = (16, 32)
SEEDS = (0, 1, 2)


def diagonal_partition() -> torch.Tensor:
    return grid_module_partition(N_FEATURES)


def random_partition(seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(N_FEATURES, generator=generator).reshape(N_MODULES, MODULE_SIZE)
    return perm.sort(dim=1).values


def one_per_module(count: int, partition: torch.Tensor, seed: int) -> torch.Tensor:
    """Data matched to ``partition``: exactly one active feature per module."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rows = []
    for _ in range(count):
        chosen = [
            partition[d][int(torch.randint(MODULE_SIZE, (1,), generator=generator))]
            for d in range(N_MODULES)
        ]
        rows.append(torch.stack(chosen).sort().values)
    return torch.stack(rows)


def arbitrary(count: int, seed: int) -> torch.Tensor:
    """Data no partition was chosen for: arbitrary 4-subsets of the features."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.stack(
        [torch.randperm(N_FEATURES, generator=generator)[:4].sort().values for _ in range(count)]
    )


def representable_fraction(patterns: torch.Tensor, partition: torch.Tensor) -> float:
    good = sum(
        int(all(int(torch.isin(module, pattern).sum()) <= 1 for module in partition))
        for pattern in patterns
    )
    return good / patterns.shape[0]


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


def correct(memory, cue: torch.Tensor, pattern: torch.Tensor, seed: int) -> int:
    predicted = recall(memory, cue, parameters=PARAMETERS, seed=seed)
    return int(torch.equal(predicted, pattern))


PARAMETERS = BCPNNHiddenParameters()
PARTITIONS = {"diagonal": diagonal_partition(), "random": random_partition(0)}

print(f"{'partition':<10} {'data':<14} {'M':>3} {'represent':>10} {'exact':>7}")
report: dict[str, dict[str, float]] = {}
for partition_name, partition in PARTITIONS.items():
    for data_name in ("one-per-module", "arbitrary"):
        for count in COUNTS:
            exact = represented = 0.0
            for seed in SEEDS:
                if data_name == "one-per-module":
                    patterns = one_per_module(count, partition, seed)
                else:
                    patterns = arbitrary(count, seed)
                memory = fit(patterns, parameters=PARAMETERS, modules=partition, seed=seed)
                represented += representable_fraction(patterns, partition)
                cues = unambiguous_cues(patterns)
                hits = sum(correct(memory, cue, patterns[pid], seed) for pid, cue in cues)
                exact += hits / max(len(cues), 1)
            key = f"{partition_name}/{data_name}/{count}"
            report[key] = {
                "representable_fraction": represented / len(SEEDS),
                "exact": exact / len(SEEDS),
            }
            print(
                f"{partition_name:<10} {data_name:<14} {count:>3} "
                f"{represented / len(SEEDS):>10.2f} {exact / len(SEEDS):>7.3f}"
            )

print()
print(json.dumps(report, indent=2, sort_keys=True))
