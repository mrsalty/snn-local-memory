import torch

from snn.bcpnn_eval import (
    arbitrary_patterns,
    completion_metrics,
    glyph_patterns,
    glyph_variant_activity,
    nearest_completion,
    occlude_activity,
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


def test_nearest_completion_returns_the_retrieved_pattern_not_the_partial_cue():
    patterns = (torch.tensor([0, 1, 2], dtype=torch.int64), torch.tensor([3, 4], dtype=torch.int64))
    assert nearest_completion(torch.tensor([0, 1], dtype=torch.int64), patterns) == {0, 1, 2}


def test_glyph_variants_are_deterministic_and_retain_clean_targets():
    first = glyph_variant_activity(glyph_patterns(), seed=2, variants_per_glyph=3)
    second = glyph_variant_activity(glyph_patterns(), seed=2, variants_per_glyph=3)
    inputs, targets, labels = first
    assert inputs.shape == targets.shape == (30, 25)
    assert labels.tolist() == [label for label in range(10) for _ in range(3)]
    assert torch.equal(inputs, second[0])
    assert torch.equal(targets, second[1])
    assert torch.equal(labels, second[2])
    assert torch.all(inputs.sum(dim=1) > 0)


def test_occlude_activity_returns_nonempty_subset_of_each_row():
    activity, _, _ = glyph_variant_activity(glyph_patterns(), seed=3, variants_per_glyph=1)
    cues = occlude_activity(activity, keep=0.5, seed=4)
    assert len(cues) == activity.shape[0]
    for row, cue in zip(activity, cues, strict=True):
        assert cue.numel() > 0
        assert torch.all(row[cue] == 1.0)
