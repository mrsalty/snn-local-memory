"""Experiment 009: hidden population vs feature-unit baseline on the 008 protocol.

Same frozen protocol as experiment 008: random one-active-per-module patterns,
primary metric = exact completion on unambiguous two-feature cues, development
seeds.  Run::

    .venv/bin/python scripts/run_bcpnn_hidden_capacity.py
"""

import json
from itertools import combinations

import torch

from snn.bcpnn_hidden import BCPNNHiddenParameters
from snn.bcpnn_hidden import fit as hidden_fit
from snn.bcpnn_hidden import recall as hidden_recall
from snn.bcpnn_spiking import BCPNNParameters, grid_module_partition, recall
from snn.bcpnn_spiking import fit as spiking_fit

MODULES = grid_module_partition()
COUNTS = (4, 8, 16, 32, 64)
DEV_SEEDS = (0, 1, 2)
CONFIRM_SEEDS = tuple(range(300, 320))
LEVERS = ("baseline_007", "hidden_h16", "hidden_h32", "hidden_h64")
BCPNNPARAMS = BCPNNParameters()


def random_patterns(count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rows = []
    for _ in range(count):
        pick = torch.randint(MODULES.shape[1], (MODULES.shape[0],), generator=generator)
        chosen = [MODULES[d][pick[d]] for d in range(MODULES.shape[0])]
        rows.append(torch.stack(chosen).sort().values)
    return torch.stack(rows)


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


def build_predictor(lever: str, patterns: torch.Tensor, seed: int):
    """Fit one model and return a cue -> predicted-feature-index callable."""
    if lever == "baseline_007":
        memory = spiking_fit(patterns, parameters=BCPNNPARAMS, seed=seed)

        def predict_baseline(cue: torch.Tensor) -> torch.Tensor:
            readout = recall(memory, cue, parameters=BCPNNPARAMS)
            return torch.nonzero(readout >= 0.5).flatten()

        return predict_baseline
    hidden = int(lever.split("_h")[1])
    parameters = BCPNNHiddenParameters(hidden_per_module=hidden)
    memory = hidden_fit(patterns, parameters=parameters, seed=seed)
    return lambda cue: hidden_recall(memory, cue, parameters=parameters, seed=seed)


def sweep(levers, counts, seeds) -> dict[str, dict[int, dict[str, float]]]:
    print(f"{'lever':<14} {'M':>3} {'cues':>6} {'exact':>7} {'free_rec':>9}")
    report: dict[str, dict[int, dict[str, float]]] = {}
    for lever in levers:
        report[lever] = {}
        for count in counts:
            exact = recovered = total = 0
            for seed in seeds:
                patterns = random_patterns(count, seed)
                predictor = build_predictor(lever, patterns, seed)
                for pattern_id, cue in unambiguous_cues(patterns):
                    predicted = predictor(cue)
                    clamped = set(cue.tolist())
                    free_predicted = set(predicted.tolist()) - clamped
                    free_expected = set(patterns[pattern_id].tolist()) - clamped
                    exact += int(free_predicted == free_expected)
                    recovered += len(free_expected & free_predicted) / len(free_expected)
                    total += 1
            report[lever][count] = {
                "unambiguous_cues": total / len(seeds),
                "exact": exact / total,
                "free_recovered": recovered / total,
            }
            row = report[lever][count]
            print(
                f"{lever:<14} {count:>3} {row['unambiguous_cues']:>6.1f} "
                f"{row['exact']:>7.3f} {row['free_recovered']:>9.3f}"
            )
    print()
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    import sys

    if "--confirm" in sys.argv[1:]:
        sweep(("baseline_007", "hidden_h32", "hidden_h64"), (16, 32, 64), CONFIRM_SEEDS)
    else:
        sweep(LEVERS, COUNTS, DEV_SEEDS)


if __name__ == "__main__":
    main()

