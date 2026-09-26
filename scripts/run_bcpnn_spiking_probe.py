"""Run the standalone spiking BCPNN baseline on all project two-feature cues."""

import json

import torch

from snn.bcpnn_spiking import fit, recall, recall_with_persistence
from snn.encoding import grid_patterns, two_feature_cues

patterns = grid_patterns()
memory = fit(patterns)
cue_time = 0
post_cue = 0
for pattern_id, cue in two_feature_cues(patterns):
    clamped = torch.nonzero(recall(memory, cue) >= 0.5).flatten()
    _, released = recall_with_persistence(memory, cue)
    cue_time += int(torch.equal(clamped, patterns[pattern_id]))
    post_cue += int(torch.equal(torch.nonzero(released >= 0.5).flatten(), patterns[pattern_id]))
print(
    json.dumps(
        {
            "cue_time_completion": cue_time / 48,
            "post_cue_completion": post_cue / 48,
            "positive_weight": float(memory.weight[0, 1]),
            "negative_weight": float(memory.weight[0, 5]),
            "mean_marginal": float(memory.marginal.mean()),
        },
        indent=2,
    )
)
