"""Held-out glyph-variant completion benchmark.

Training contains shifted/noisy variants of each glyph; evaluation uses variants
from a disjoint random seed and further occludes each cue.  The paired BCPNN
decoder receives a corrupted input and its clean source glyph during learning.
The lookup baseline is label-aware: it finds the nearest training input and
returns that example's clean target.

    .venv/bin/python scripts/run_bcpnn_glyph_variants.py
    .venv/bin/python scripts/run_bcpnn_glyph_variants.py --confirm
"""

import argparse

import torch

from snn.bcpnn_eval import (
    completion_metrics,
    glyph_patterns,
    glyph_variant_activity,
    nearest_pattern,
    occlude_activity,
    summarise,
)
from snn.bcpnn_reconstruction import fit_paired, recall_paired
from snn.bcpnn_sparse import BCPNNSparseParameters, fit_binary
from snn.bcpnn_sparse import recall as sparse_recall

KEEP_LEVELS = (0.4, 0.6, 0.8)
TRAIN_VARIANTS = 12
TEST_VARIANTS = 5


def lookup_completion(cue: torch.Tensor, inputs: torch.Tensor, targets: torch.Tensor) -> set[int]:
    overlap = inputs[:, cue].sum(dim=1)
    index = int(torch.argmax(overlap))
    return set(torch.nonzero(targets[index]).flatten().tolist())


def evaluate(seed: int) -> dict[str, dict[str, float]]:
    patterns = glyph_patterns()
    train_inputs, train_targets, _ = glyph_variant_activity(
        patterns, seed=seed, variants_per_glyph=TRAIN_VARIANTS
    )
    test_inputs, test_targets, test_labels = glyph_variant_activity(
        patterns, seed=10_000 + seed, variants_per_glyph=TEST_VARIANTS
    )
    parameters = BCPNNSparseParameters(
        n_features=25, n_hidden=256, readout_mode="threshold", readout_threshold=-1.0
    )
    sparse_memory = fit_binary(train_inputs, parameters=parameters, seed=seed)
    reconstruction_memory = fit_paired(
        train_inputs, train_targets, parameters=parameters, seed=seed
    )
    results = {"lookup": [], "sparse": [], "reconstruction": []}
    for keep in KEEP_LEVELS:
        cues = occlude_activity(test_inputs, keep=keep, seed=20_000 + 10 * seed + int(keep * 10))
        for cue, target, label in zip(cues, test_targets, test_labels, strict=True):
            expected = set(torch.nonzero(target).flatten().tolist())
            predictions = {
                "lookup": lookup_completion(cue, train_inputs, train_targets),
                "sparse": set(
                    sparse_recall(sparse_memory, cue, parameters=parameters, seed=seed).tolist()
                ),
                "reconstruction": set(
                    recall_paired(
                        reconstruction_memory, cue, parameters=parameters, seed=seed
                    ).tolist()
                ),
            }
            for model, predicted in predictions.items():
                row = completion_metrics(predicted, expected)
                row["nearest_ok"] = float(nearest_pattern(predicted, patterns) == int(label))
                results[model].append(row)
    return {model: summarise(rows) for model, rows in results.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--confirm", action="store_true", help="use a fresh 20-seed confirmation range"
    )
    args = parser.parse_args()
    seeds = range(500, 520) if args.confirm else range(5)
    reports = [evaluate(seed) for seed in seeds]
    print(f"{'model':<16} {'exact':>7} {'f1':>6} {'precision':>10} {'recall':>7} {'nearest':>8}")
    for model in ("lookup", "sparse", "reconstruction"):
        result = summarise([report[model] for report in reports])
        print(
            f"{model:<16} {result['exact']:>7.3f} {result['f1']:>6.3f} "
            f"{result['precision']:>10.3f} {result['recall']:>7.3f} "
            f"{result['nearest_ok']:>8.3f}"
        )


if __name__ == "__main__":
    main()
