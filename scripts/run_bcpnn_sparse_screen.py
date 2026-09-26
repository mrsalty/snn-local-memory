"""Experiment 012: one-factor-at-a-time screen, freeze, and fresh-seed confirmation.

Screens the sparse-code BCPNN parameters that came from prototyping rather than a
frozen screen, holds the rest at the 011 defaults, freezes the best setting and
confirms it on a fresh seed range that has not been used before.

    .venv/bin/python scripts/run_bcpnn_sparse_screen.py            # screen, seeds 0-4
    .venv/bin/python scripts/run_bcpnn_sparse_screen.py --confirm  # seeds 400-419
"""

import json
import sys
from itertools import combinations

import torch

from snn.bcpnn_sparse import BCPNNSparseParameters, fit, recall

N_FEATURES = 16
COUNTS = (16, 32, 64)
SCREEN_SEEDS = (0, 1, 2, 3, 4)
CONFIRM_SEEDS = tuple(range(400, 420))
FACTORS = {
    "sparsity": (0.03, 0.04, 0.05, 0.06),
    "alpha": (0.005, 0.01, 0.02, 0.05),
    "beta": (0.002, 0.005, 0.01, 0.02),
    "n_hidden": (32, 64, 128, 256),
}
DEFAULT = BCPNNSparseParameters()
# Frozen from the development-screen result above: only n_hidden moved (64 -> 256);
# sparsity=0.04, alpha=0.01 and beta=0.01 are the 011 defaults the screen selected.
FROZEN = BCPNNSparseParameters(n_hidden=256)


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


def evaluate(parameters: BCPNNSparseParameters, seeds, counts=COUNTS) -> dict[str, float]:
    """Pooled exact completion and the per-store-size breakdown."""
    per_count: dict[int, float] = {}
    for count in counts:
        exact = total = 0
        for seed in seeds:
            patterns = arbitrary(count, seed)
            memory = fit(patterns, parameters=parameters, seed=seed)
            for pattern_id, cue in unambiguous_cues(patterns):
                clamped = set(cue.tolist())
                predicted = set(recall(memory, cue, parameters=parameters, seed=seed).tolist())
                expected = set(patterns[pattern_id].tolist())
                exact += int((predicted - clamped) == (expected - clamped))
                total += 1
        per_count[count] = exact / max(total, 1)
    overall = sum(per_count.values()) / len(per_count)
    return {"overall": overall, **{f"M={c}": per_count[c] for c in counts}}


def screen() -> dict[str, dict[str, dict[str, float]]]:
    report: dict[str, dict[str, dict[str, float]]] = {}
    for factor, values in FACTORS.items():
        report[factor] = {}
        print(f"--- {factor} (others at 011 defaults) ---")
        for value in values:
            parameters = BCPNNSparseParameters(**{factor: value})
            row = evaluate(parameters, SCREEN_SEEDS)
            report[factor][str(value)] = row
            breakdown = "  ".join(f"{key}={row[key]:.3f}" for key in row if key != "overall")
            print(f"  {factor}={value:<6} overall={row['overall']:.3f}   {breakdown}")
        best = max(report[factor], key=lambda key: report[factor][key]["overall"])
        print(f"  -> best {factor} = {best}")
    return report


if __name__ == "__main__":
    if "--confirm" in sys.argv[1:]:
        print(f"{'setting':<28} {'overall':>8} {'M=16':>7} {'M=32':>7} {'M=64':>7}")
        result = {}
        for name, parameters in (("011 default", DEFAULT), ("frozen 012", FROZEN)):
            row = evaluate(parameters, CONFIRM_SEEDS)
            result[name] = row
            print(
                f"{name:<28} {row['overall']:>8.3f} {row['M=16']:>7.3f} "
                f"{row['M=32']:>7.3f} {row['M=64']:>7.3f}"
            )
        print()
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(json.dumps(screen(), indent=2, sort_keys=True))
