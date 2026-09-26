import torch

from snn.bcpnn_eval import (
    arbitrary_patterns,
    completion_metrics,
    summarise,
    unambiguous_cues,
)


def test_completion_metrics_separate_misses_from_extras():
    perfect = completion_metrics({1, 2}, {1, 2})
    assert perfect == {"exact": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    missing = completion_metrics({1}, {1, 2})
    assert missing["exact"] == 0.0
    assert missing["precision"] == 1.0
    assert missing["recall"] == 0.5
    extra = completion_metrics({1, 2, 3}, {1, 2})
    assert extra["exact"] == 0.0
    assert abs(extra["precision"] - 2.0 / 3.0) < 1e-12
    assert extra["recall"] == 1.0
    nothing = completion_metrics(set(), {1, 2})
    assert nothing["precision"] == 0.0
    assert nothing["recall"] == 0.0


def test_arbitrary_patterns_are_sorted_unique_and_in_range():
    patterns = arbitrary_patterns(5, 0, n_features=16, active=4)
    assert patterns.shape == (5, 4)
    for pattern in patterns:
        assert torch.equal(pattern, pattern.sort().values)
        assert torch.unique(pattern).numel() == 4
        assert int(pattern.max()) < 16


def test_arbitrary_patterns_reject_impossible_sparsity():
    try:
        arbitrary_patterns(2, 0, n_features=4, active=5)
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


def test_unambiguous_cues_skip_pairs_shared_by_two_patterns():
    patterns = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=torch.int64)
    pairs = [tuple(cue.tolist()) for _, cue in unambiguous_cues(patterns)]
    assert (0, 1) not in pairs
    assert (0, 2) in pairs


def test_summarise_averages_each_metric():
    summary = summarise([completion_metrics({1}, {1}), completion_metrics({1}, {2})])
    assert summary["exact"] == 0.5
    assert abs(summary["precision"] - 0.5) < 1e-12
