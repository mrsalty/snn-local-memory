"""Experiment 008: frozen capacity sweep for the spiking BCPNN.

The protocol is frozen in ``docs/experiments/008_bcpnn_capacity.md`` before any
run.  Pattern family: random patterns with exactly one active feature per module.
Primary metric: exact completion on *unambiguous* cues, i.e. two-feature cues
whose pair occurs in exactly one stored pattern.  Development seeds only; a
frozen setting would be confirmed on fresh seeds 300-319.

Run::

    .venv/bin/python scripts/run_bcpnn_capacity.py
"""

import json
from itertools import combinations

import torch

from snn.bcpnn_spiking import BCPNNParameters, fit, grid_module_partition, recall

MODULES = grid_module_partition()
COUNTS = (4, 8, 16, 32, 64, 128)
DEV_SEEDS = (0, 1, 2, 3, 4)
CONFIRM_SEEDS = tuple(range(300, 320))
LEVERS = (
    "baseline",
    "negative_gain_2",
    "negative_gain_4",
    "rare_pair_beta_1",
    "rare_pair_beta_2",
)


def lever_parameters(name: str, count: int) -> BCPNNParameters:
    """Return the frozen parameter setting for one lever at one store size.

    ``rare_pair_beta_k`` is scale-free: it treats a pair as non-associated unless
    it co-occurs in at least ``k`` of the stored patterns, so the floor is ``k/M``
    rather than a fixed probability.
    """
    if name == "baseline":
        return BCPNNParameters()
    if name == "negative_gain_2":
        return BCPNNParameters(negative_gain=2.0)
    if name == "negative_gain_4":
        return BCPNNParameters(negative_gain=4.0)
    if name == "rare_pair_beta_1":
        return BCPNNParameters(rare_pair_floor=1.0 / count)
    if name == "rare_pair_beta_2":
        return BCPNNParameters(rare_pair_floor=2.0 / count)
    raise ValueError(f"unknown lever {name}")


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


def evaluate(patterns: torch.Tensor, memory, parameters: BCPNNParameters) -> dict[str, float]:
    cues = unambiguous_cues(patterns)
    exact = recovered = extras = 0
    for pattern_id, cue in cues:
        readout = recall(memory, cue, parameters=parameters)
        clamped = set(cue.tolist())
        active = set(torch.nonzero(readout >= 0.5).flatten().tolist())
        free_active = active - clamped
        free_expected = set(patterns[pattern_id].tolist()) - clamped
        exact += int(free_active == free_expected)
        recovered += len(free_expected & free_active)
        extras += len(free_active - free_expected)
    total = max(len(cues), 1)
    return {
        "unambiguous_cues": len(cues),
        "exact": exact / total,
        "free_recovered": recovered / (2 * total),
        "extras": extras / total,
    }


def main() -> None:
    import sys

    confirm_mode = "--confirm" in sys.argv[1:]
    levers = ("baseline", "negative_gain_4") if confirm_mode else LEVERS
    seeds = CONFIRM_SEEDS if confirm_mode else DEV_SEEDS
    report: dict[str, dict[int, dict[str, float]]] = {}
    for name in levers:
        report[name] = {}
        for count in COUNTS:
            parameters = lever_parameters(name, count)
            rows = []
            for seed in seeds:
                patterns = random_patterns(count, seed)
                memory = fit(patterns, parameters=parameters, seed=seed)
                rows.append(evaluate(patterns, memory, parameters))
            report[name][count] = {
                key: sum(row[key] for row in rows) / len(rows) for key in rows[0]
            }
    print("lever                    M   cues  exact  free_rec  extras")
    for name in levers:
        for count in COUNTS:
            row = report[name][count]
            print(
                f"{name:<24}{count:>4}{row['unambiguous_cues']:>6}"
                f"{row['exact']:>7.3f}{row['free_recovered']:>10.3f}{row['extras']:>8.2f}"
            )
    print()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
