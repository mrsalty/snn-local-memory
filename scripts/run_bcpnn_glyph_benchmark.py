"""Experiment 015: structured glyph-occlusion benchmark.

A more realistic task than random k-of-n patterns: ten digit glyphs on a 5x5 pixel
grid, where active pixels cluster into strokes and patterns overlap heavily.  Cues
are formed by occluding a fraction of the active pixels.  Compares a
nearest-stored-glyph baseline, the feature-unit model (007) and the sparse-code
model (012/013) with the cardinality-free read-out.

    .venv/bin/python scripts/run_bcpnn_glyph_benchmark.py
"""

import json

import torch

from snn.bcpnn_eval import (
    completion_metrics,
    glyph_patterns,
    nearest_completion,
    nearest_pattern,
    occluded_cues,
    summarise,
)
from snn.bcpnn_sparse import BCPNNSparseParameters, fit_binary
from snn.bcpnn_sparse import recall as sparse_recall
from snn.bcpnn_spiking import BCPNNParameters
from snn.bcpnn_spiking import fit_binary as unit_fit_binary
from snn.bcpnn_spiking import recall as unit_recall

PATTERNS = glyph_patterns()
N_FEATURES = 25
KEEP_LEVELS = (0.4, 0.6, 0.8)
SEEDS = (0, 1, 2, 3, 4)
SPARSE = BCPNNSparseParameters(
    n_features=N_FEATURES, n_hidden=256, readout_mode="threshold", readout_threshold=-1.0
)
UNIT = BCPNNParameters(n_features=N_FEATURES, module_size=5)


def activity_matrix() -> torch.Tensor:
    matrix = torch.zeros((len(PATTERNS), N_FEATURES), dtype=torch.float64)
    for index, pattern in enumerate(PATTERNS):
        matrix[index, pattern] = 1.0
    return matrix


def score(predicted: set[int], pattern_id: int, rows: list[dict[str, float]]) -> None:
    row = completion_metrics(predicted, set(PATTERNS[pattern_id].tolist()))
    row["nearest_ok"] = float(nearest_pattern(predicted, PATTERNS) == pattern_id)
    rows.append(row)


print(f"{'model':<16} {'keep':>5} {'exact':>7} {'f1':>6} {'nearest':>8}")
report: dict[str, dict[str, float]] = {}
activity = activity_matrix()
for keep in KEEP_LEVELS:
    for model in ("nearest", "baseline_007", "sparse"):
        rows: list[dict[str, float]] = []
        for seed in SEEDS:
            cues = occluded_cues(PATTERNS, keep=keep, seed=seed)
            if model == "nearest":
                for pattern_id, cue in cues:
                    # This baseline retrieves a stored glyph using the cue.  Score
                    # that retrieved glyph, not the partial cue used to retrieve it.
                    score(nearest_completion(cue, PATTERNS), pattern_id, rows)
                continue
            if model == "baseline_007":
                memory = unit_fit_binary(activity, parameters=UNIT, seed=seed)
                for pattern_id, cue in cues:
                    readout = unit_recall(memory, cue, parameters=UNIT, seed=seed)
                    active = set(torch.nonzero(readout >= 0.5).flatten().tolist())
                    score(active, pattern_id, rows)
                continue
            memory = fit_binary(activity, parameters=SPARSE, seed=seed)
            for pattern_id, cue in cues:
                predicted = set(sparse_recall(memory, cue, parameters=SPARSE, seed=seed).tolist())
                score(predicted, pattern_id, rows)
        row = summarise(rows)
        report[f"keep={keep},{model}"] = row
        print(
            f"{model:<16} {keep:>5} {row['exact']:>7.3f} {row['f1']:>6.3f} "
            f"{row['nearest_ok']:>8.3f}"
        )

print()
print(json.dumps(report, indent=2, sort_keys=True))
