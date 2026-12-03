"""Screen and confirm paired BCPNN reconstruction parameters on glyph variants.

The task contract is fixed before the screen: 12 training variants per glyph with
one-pixel shifts, 12% dropout, and 2% added-pixel noise; test variants use a
disjoint seed and are evaluated at keep ∈ {0.4, 0.6, 0.8}.  Only model parameters
are selected on development seeds.

    .venv/bin/python scripts/run_bcpnn_reconstruction_screen.py
    .venv/bin/python scripts/run_bcpnn_reconstruction_screen.py --confirm
"""

import argparse
from dataclasses import dataclass

import torch

from snn.bcpnn_eval import (
    completion_metrics,
    glyph_patterns,
    glyph_variant_activity,
    occlude_activity,
    summarise,
)
from snn.bcpnn_reconstruction import fit_paired, recall_paired
from snn.bcpnn_sparse import BCPNNSparseParameters

KEEP_LEVELS = (0.4, 0.6, 0.8)
TRAIN_VARIANTS = 12
TEST_VARIANTS = 5


@dataclass(frozen=True)
class Configuration:
    n_hidden: int
    sparsity: float
    threshold: float


SCREEN = tuple(
    Configuration(n_hidden, sparsity, threshold)
    for n_hidden in (128, 256)
    for sparsity in (0.03, 0.04, 0.05)
    for threshold in (-2.0, -1.0, 0.0)
)
FROZEN = Configuration(n_hidden=128, sparsity=0.03, threshold=0.0)


def score(configuration: Configuration, seeds: range) -> dict[str, float]:
    rows: list[dict[str, float]] = []
    parameters = BCPNNSparseParameters(
        n_features=25,
        n_hidden=configuration.n_hidden,
        sparsity=configuration.sparsity,
        readout_mode="threshold",
        readout_threshold=configuration.threshold,
    )
    patterns = glyph_patterns()
    for seed in seeds:
        train_inputs, train_targets, _ = glyph_variant_activity(
            patterns, seed=seed, variants_per_glyph=TRAIN_VARIANTS
        )
        test_inputs, test_targets, _ = glyph_variant_activity(
            patterns, seed=10_000 + seed, variants_per_glyph=TEST_VARIANTS
        )
        memory = fit_paired(train_inputs, train_targets, parameters=parameters, seed=seed)
        for keep in KEEP_LEVELS:
            cues = occlude_activity(
                test_inputs, keep=keep, seed=20_000 + 10 * seed + int(keep * 10)
            )
            for cue, target in zip(cues, test_targets, strict=True):
                predicted = set(
                    recall_paired(memory, cue, parameters=parameters, seed=seed).tolist()
                )
                expected = set(torch.nonzero(target).flatten().tolist())
                rows.append(completion_metrics(predicted, expected))
    return summarise(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--confirm", action="store_true", help="evaluate only the frozen configuration"
    )
    args = parser.parse_args()
    configurations = (FROZEN,) if args.confirm else SCREEN
    seeds = range(500, 520) if args.confirm else range(5)
    print(
        f"{'hidden':>6} {'sparse':>6} {'threshold':>9} {'exact':>7} {'f1':>6} "
        f"{'precision':>10} {'recall':>7}"
    )
    for configuration in configurations:
        result = score(configuration, seeds)
        print(
            f"{configuration.n_hidden:>6} {configuration.sparsity:>6.2f} "
            f"{configuration.threshold:>9.1f} {result['exact']:>7.3f} {result['f1']:>6.3f} "
            f"{result['precision']:>10.3f} {result['recall']:>7.3f}"
        )


if __name__ == "__main__":
    main()
