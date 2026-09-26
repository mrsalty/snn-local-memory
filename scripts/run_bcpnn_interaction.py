"""Experiment 014a: does `sparsity` interact with `n_hidden`?

The 012 screen was one factor at a time, so it could not see an interaction.  This
runs the two factors jointly and reports precision/recall/F1 as well as exact match.

    .venv/bin/python scripts/run_bcpnn_interaction.py
"""

import json

from snn.bcpnn_eval import arbitrary_patterns, completion_metrics, summarise, unambiguous_cues
from snn.bcpnn_sparse import BCPNNSparseParameters, fit, recall

SPARSITIES = (0.03, 0.04, 0.05)
HIDDEN = (128, 256)
SEEDS = (0, 1, 2, 3, 4)
COUNTS = (16, 32, 64)


def run(parameters: BCPNNSparseParameters, seeds, counts) -> dict[str, float]:
    rows: list[dict[str, float]] = []
    for count in counts:
        for seed in seeds:
            patterns = arbitrary_patterns(count, seed)
            memory = fit(patterns, parameters=parameters, seed=seed)
            for pattern_id, cue in unambiguous_cues(patterns):
                withheld = set(cue.tolist())
                predicted = set(recall(memory, cue, parameters=parameters, seed=seed).tolist())
                rows.append(
                    completion_metrics(
                        predicted - withheld, set(patterns[pattern_id].tolist()) - withheld
                    )
                )
    return summarise(rows)


print(f"{'sparsity':>9} {'n_hidden':>9} {'exact':>7} {'f1':>6} {'precision':>10} {'recall':>7}")
report: dict[str, dict[str, float]] = {}
for sparsity in SPARSITIES:
    for n_hidden in HIDDEN:
        parameters = BCPNNSparseParameters(sparsity=sparsity, n_hidden=n_hidden)
        row = run(parameters, SEEDS, COUNTS)
        report[f"sparsity={sparsity},n_hidden={n_hidden}"] = row
        print(
            f"{sparsity:>9} {n_hidden:>9} {row['exact']:>7.3f} {row['f1']:>6.3f} "
            f"{row['precision']:>10.3f} {row['recall']:>7.3f}"
        )

print()
print(json.dumps(report, indent=2, sort_keys=True))
