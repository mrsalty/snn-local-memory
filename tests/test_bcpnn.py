import torch

from snn.bcpnn import fit, recall
from snn.encoding import grid_patterns, two_feature_cues


def test_bcpnn_learns_positive_cooccurrence_and_negative_noncooccurrence():
    memory = fit(grid_patterns())
    assert memory.weight[0, 1] > 0  # same row
    assert memory.weight[0, 5] < 0  # neither same row nor column


def test_bcpnn_recovers_all_grid_patterns_from_two_feature_cues():
    patterns = grid_patterns()
    memory = fit(patterns)
    for pattern_id, cue in two_feature_cues(patterns):
        predicted = torch.nonzero(recall(memory, cue) >= 0.5).flatten()
        assert torch.equal(predicted, patterns[pattern_id])
