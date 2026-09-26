import pytest
import torch

from snn.bcpnn import fit as rate_fit
from snn.bcpnn_spiking import (
    BCPNNParameters,
    fit,
    grid_module_partition,
    recall,
    recall_with_persistence,
)
from snn.encoding import grid_patterns, two_feature_cues


def test_grid_module_partition_is_a_disjoint_cover():
    modules = grid_module_partition()
    assert modules.shape == (4, 4)
    assert torch.equal(modules.flatten().sort().values, torch.arange(16))
    assert modules.dtype == torch.int64


def test_every_grid_pattern_holds_one_feature_per_module():
    patterns = grid_patterns()
    modules = grid_module_partition()
    for pattern in patterns:
        for module in modules:
            assert int(torch.isin(module, pattern).sum()) == 1


def test_fit_reproduces_rate_baseline_effective_weights():
    patterns = grid_patterns()
    spiking = fit(patterns)
    rate = rate_fit(patterns)
    assert spiking.weight[0, 1] > 0  # same row
    assert spiking.weight[0, 5] < 0  # neither same row nor column
    difference = (spiking.weight - rate.weight).abs()
    difference.fill_diagonal_(0.0)
    assert float(difference.max()) < 0.15
    assert torch.equal(torch.sign(spiking.weight), torch.sign(rate.weight))


def test_marginals_match_empirical_feature_probabilities():
    patterns = grid_patterns()
    memory = fit(patterns)
    # Each of the 16 features appears in exactly two of the eight patterns.
    assert torch.allclose(memory.marginal, torch.full((16,), 0.25, dtype=torch.float64), atol=0.03)
    assert torch.all(memory.joint.diagonal() >= memory.marginal)


def test_capacity_levers_default_to_no_ops():
    patterns = grid_patterns()
    baseline = fit(patterns)
    assert torch.equal(
        fit(patterns, parameters=BCPNNParameters(negative_gain=1.0)).weight, baseline.weight
    )
    assert torch.equal(
        fit(patterns, parameters=BCPNNParameters(rare_pair_floor=0.0)).weight, baseline.weight
    )


def test_negative_gain_sharpens_only_negative_weights():
    patterns = grid_patterns()
    baseline = fit(patterns)
    sharpened = fit(patterns, parameters=BCPNNParameters(negative_gain=2.0))
    positive = baseline.weight > 0
    negative = baseline.weight < 0
    assert torch.equal(sharpened.weight[positive], baseline.weight[positive])
    assert torch.allclose(sharpened.weight[negative], 2.0 * baseline.weight[negative])


def test_rare_pair_floor_treats_rare_pairs_as_non_associated():
    patterns = grid_patterns()
    baseline = fit(patterns)
    # Grid pairs co-occur in exactly one of eight patterns (p_ij = 0.125) or never.
    floored = fit(patterns, parameters=BCPNNParameters(rare_pair_floor=0.3))
    assert torch.all(floored.weight[baseline.weight > 0] < 0.0)
    # The diagonal carries the marginal and must be exempt from the floor.
    assert torch.equal(floored.joint.diagonal(), baseline.joint.diagonal())


def test_fit_is_seed_deterministic():
    patterns = grid_patterns()
    first = fit(patterns, seed=0)
    second = fit(patterns, seed=0)
    other = fit(patterns, seed=1)
    assert torch.equal(first.weight, second.weight)
    assert not torch.equal(first.weight, other.weight)


def test_recall_recovers_all_grid_patterns_from_two_feature_cues():
    patterns = grid_patterns()
    memory = fit(patterns)
    for pattern_id, cue in two_feature_cues(patterns):
        predicted = torch.nonzero(recall(memory, cue) >= 0.5).flatten()
        assert torch.equal(predicted, patterns[pattern_id])


def test_recall_is_seed_deterministic():
    patterns = grid_patterns()
    memory = fit(patterns)
    cue = patterns[0][:2].clone()
    assert torch.equal(recall(memory, cue, seed=3), recall(memory, cue, seed=3))


def test_recall_sustains_the_pattern_after_the_cue_is_released():
    patterns = grid_patterns()
    memory = fit(patterns)
    for pattern_id, cue in two_feature_cues(patterns):
        cue_time, post_cue = recall_with_persistence(memory, cue)
        assert torch.equal(torch.nonzero(cue_time >= 0.5).flatten(), patterns[pattern_id])
        assert torch.equal(torch.nonzero(post_cue >= 0.5).flatten(), patterns[pattern_id])


def test_invalid_inputs_are_rejected():
    patterns = grid_patterns()
    memory = fit(patterns)
    with pytest.raises(ValueError):
        fit(patterns.to(torch.int32))
    with pytest.raises(ValueError):
        fit(torch.zeros((8, 4), dtype=torch.int64) + 16)
    with pytest.raises(ValueError):
        recall(memory, torch.tensor([0, 0], dtype=torch.int64))  # duplicate cue
    with pytest.raises(ValueError):
        recall(memory, torch.tensor([16], dtype=torch.int64))  # out of range
    with pytest.raises(ValueError):
        BCPNNParameters(steps=0)
    with pytest.raises(ValueError):
        BCPNNParameters(cue_steps=40)  # must be smaller than steps
    with pytest.raises(ValueError):
        BCPNNParameters(temperature=-1.0)
    with pytest.raises(ValueError):
        BCPNNParameters(negative_gain=0.5)  # must be at least 1.0
    with pytest.raises(ValueError):
        BCPNNParameters(rare_pair_floor=1.0)  # must be in [0, 1)
    with pytest.raises(ValueError):
        grid_module_partition(15)  # not a perfect square
