"""Screen the sparse BCPNN threshold read-out on the glyph benchmark.

The threshold is calibrated only from development occlusion seeds, pooling the
three keep levels.  ``--confirm`` evaluates the frozen choice on a fresh seed
range without searching again.

    .venv/bin/python scripts/run_bcpnn_glyph_readout_screen.py
    .venv/bin/python scripts/run_bcpnn_glyph_readout_screen.py --confirm
"""

import argparse

import torch

from snn.bcpnn_eval import (
    completion_metrics,
    glyph_patterns,
    nearest_pattern,
    occluded_cues,
    summarise,
)
from snn.bcpnn_sparse import BCPNNSparseParameters, fit_binary
from snn.bcpnn_sparse import recall as sparse_recall

KEEP_LEVELS = (0.4, 0.6, 0.8)
THRESHOLDS = (-3.0, -2.0, -1.0, 0.0, 1.0)
FROZEN_THRESHOLD = -1.0


def activity_matrix(patterns: tuple[torch.Tensor, ...]) -> torch.Tensor:
    matrix = torch.zeros((len(patterns), 25), dtype=torch.float64)
    for index, pattern in enumerate(patterns):
        matrix[index, pattern] = 1.0
    return matrix


def score_threshold(threshold: float, seeds: range) -> dict[str, float]:
    patterns = glyph_patterns()
    activity = activity_matrix(patterns)
    parameters = BCPNNSparseParameters(
        n_features=25,
        n_hidden=256,
        readout_mode="threshold",
        readout_threshold=threshold,
    )
    rows: list[dict[str, float]] = []
    for seed in seeds:
        memory = fit_binary(activity, parameters=parameters, seed=seed)
        for keep in KEEP_LEVELS:
            for pattern_id, cue in occluded_cues(patterns, keep=keep, seed=seed):
                predicted = set(
                    sparse_recall(memory, cue, parameters=parameters, seed=seed).tolist()
                )
                row = completion_metrics(predicted, set(patterns[pattern_id].tolist()))
                row["nearest_ok"] = float(nearest_pattern(predicted, patterns) == pattern_id)
                row["set_size"] = float(len(predicted))
                rows.append(row)
    return summarise(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true", help="evaluate only the frozen threshold")
    args = parser.parse_args()
    seeds = range(500, 520) if args.confirm else range(5)
    thresholds = (FROZEN_THRESHOLD,) if args.confirm else THRESHOLDS
    print(
        f"{'threshold':>9} {'exact':>7} {'f1':>6} {'precision':>10} "
        f"{'recall':>7} {'nearest':>8} {'size':>6}"
    )
    for threshold in thresholds:
        row = score_threshold(threshold, seeds)
        print(
            f"{threshold:>9.1f} {row['exact']:>7.3f} {row['f1']:>6.3f} "
            f"{row['precision']:>10.3f} {row['recall']:>7.3f} {row['nearest_ok']:>8.3f} "
            f"{row['set_size']:>6.2f}"
        )


if __name__ == "__main__":
    main()
