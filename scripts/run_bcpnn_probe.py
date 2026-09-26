"""Run the compact BCPNN baseline on all project two-feature cues."""

import json

import torch

from snn.bcpnn import fit, recall
from snn.encoding import grid_patterns, two_feature_cues

patterns = grid_patterns()
memory = fit(patterns)
correct = 0
for pattern_id, cue in two_feature_cues(patterns):
    predicted = torch.nonzero(recall(memory, cue) >= 0.5).flatten()
    correct += int(torch.equal(predicted, patterns[pattern_id]))
print(
    json.dumps(
        {
            "exact_completion": correct / 48,
            "positive_weight": float(memory.weight[0, 1]),
            "negative_weight": float(memory.weight[0, 5]),
        },
        indent=2,
    )
)
