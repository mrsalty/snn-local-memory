"""Experiment 011: sparse multi-winner code vs earlier models on arbitrary data.

Same frozen metric as experiments 008-010 (exact completion on unambiguous
two-feature cues, scored on the withheld features), but the data is now arbitrary
4-subsets of the 16 features, so nothing is matched to the model.

    .venv/bin/python scripts/run_bcpnn_sparse_capacity.py            # seeds 0-2
    .venv/bin/python scripts/run_bcpnn_sparse_capacity.py --confirm  # seeds 300-319
"""

import json
import sys
from itertools import combinations

import torch

from snn.bcpnn_hidden import BCPNNHiddenParameters
from snn.bcpnn_hidden import fit as hidden_fit
from snn.bcpnn_hidden import recall as hidden_recall
from snn.bcpnn_sparse import BCPNNSparseParameters
from snn.bcpnn_sparse import fit as sparse_fit
from snn.bcpnn_sparse import recall as sparse_recall
from snn.bcpnn_spiking import BCPNNParameters
from snn.bcpnn_spiking import fit as unit_fit
from snn.bcpnn_spiking import recall as unit_recall

N_FEATURES = 16
COUNTS = (16, 32, 64)
DEV_SEEDS = (0, 1, 2)
CONFIRM_SEEDS = tuple(range(300, 320))
LEVERS = ("baseline_007", "modular_hidden", "sparse")
UNIT = BCPNNParameters()
MODULAR = BCPNNHiddenParameters()
SPARSE = BCPNNSparseParameters()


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


def build(lever: str, patterns: torch.Tensor, seed: int):
    """Fit one model and return a cue -> predicted-feature-set callable."""
    if lever == "baseline_007":
        memory = unit_fit(patterns, parameters=UNIT, seed=seed)

        def predict_unit(cue: torch.Tensor) -> set[int]:
            active = torch.nonzero(unit_recall(memory, cue, parameters=UNIT) >= 0.5).flatten()
            return set(active.tolist())

        return predict_unit
    if lever == "modular_hidden":
        memory = hidden_fit(patterns, parameters=MODULAR, seed=seed)
        return lambda cue: set(hidden_recall(memory, cue, parameters=MODULAR, seed=seed).tolist())
    memory = sparse_fit(patterns, parameters=SPARSE, seed=seed)
    return lambda cue: set(sparse_recall(memory, cue, parameters=SPARSE, seed=seed).tolist())


def sweep(levers, seeds) -> None:
    print(f"{'lever':<16} {'M':>3} {'exact':>7} {'free_rec':>9}")
    report: dict[str, dict[int, dict[str, float]]] = {}
    for lever in levers:
        report[lever] = {}
        for count in COUNTS:
            exact = recovered = total = 0
            for seed in seeds:
                patterns = arbitrary(count, seed)
                predictor = build(lever, patterns, seed)
                for pattern_id, cue in unambiguous_cues(patterns):
                    clamped = set(cue.tolist())
                    predicted = predictor(cue) - clamped
                    expected = set(patterns[pattern_id].tolist()) - clamped
                    exact += int(predicted == expected)
                    recovered += len(expected & predicted) / len(expected)
                    total += 1
            report[lever][count] = {
                "exact": exact / total,
                "free_recovered": recovered / total,
            }
            row = report[lever][count]
            print(f"{lever:<16} {count:>3} {row['exact']:>7.3f} {row['free_recovered']:>9.3f}")
    print()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    if "--confirm" in sys.argv[1:]:
        sweep(LEVERS, CONFIRM_SEEDS)
    else:
        sweep(LEVERS, DEV_SEEDS)
