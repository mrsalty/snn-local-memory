import pytest
import torch

from snn.bcpnn_hidden import BCPNNHiddenParameters, fit, recall
from snn.bcpnn_spiking import grid_module_partition
from snn.encoding import grid_patterns, two_feature_cues

FAST = BCPNNHiddenParameters(hidden_per_module=8, presentations=500)


def test_fit_is_seed_deterministic():
    patterns = grid_patterns()
    first = fit(patterns, parameters=FAST, seed=0)
    second = fit(patterns, parameters=FAST, seed=0)
    other = fit(patterns, parameters=FAST, seed=1)
    assert torch.equal(first.p_hidden, second.p_hidden)
    assert torch.equal(first.p_joint, second.p_joint)
    assert not torch.equal(first.p_hidden, other.p_hidden)


def test_hidden_code_spreads_instead_of_collapsing():
    memory = fit(grid_patterns(), seed=0)  # default hidden_per_module=32
    per_module = memory.p_hidden.reshape(memory.modules.shape[0], 32)
    # No module may collapse onto a single always-winning unit.
    assert float(per_module.max()) < 0.9
    # The code uses most of the available hidden units.
    assert int((per_module > 0.05).sum()) > 100


def test_recall_selects_one_feature_per_module():
    memory = fit(grid_patterns(), parameters=FAST, seed=0)
    cue = grid_patterns()[0][:2].clone()
    selected = recall(memory, cue, parameters=FAST, seed=0)
    assert selected.numel() == grid_module_partition().shape[0]
    for module in memory.modules:
        assert int(torch.isin(module, selected).sum()) == 1


def test_recall_recovers_all_grid_patterns_from_two_feature_cues():
    patterns = grid_patterns()
    memory = fit(patterns, seed=0)
    for pattern_id, cue in two_feature_cues(patterns):
        assert torch.equal(recall(memory, cue), patterns[pattern_id])


def test_custom_partition_is_accepted_and_used():
    patterns = grid_patterns()
    generator = torch.Generator().manual_seed(7)
    partition = torch.randperm(16, generator=generator).reshape(4, 4).sort(dim=1).values
    memory = fit(patterns, parameters=FAST, modules=partition, seed=0)
    assert torch.equal(memory.modules, partition)
    cue = patterns[0][:2].clone()
    selected = recall(memory, cue, parameters=FAST, seed=0)
    for module in partition:
        assert int(torch.isin(module, selected).sum()) == 1


def test_invalid_partition_is_rejected():
    patterns = grid_patterns()
    with pytest.raises(ValueError):
        fit(patterns, parameters=FAST, modules=torch.zeros((4, 4), dtype=torch.int64))  # repeats
    with pytest.raises(ValueError):
        fit(patterns, parameters=FAST, modules=torch.arange(15, dtype=torch.int64).reshape(3, 5))


def test_invalid_inputs_are_rejected():
    patterns = grid_patterns()
    memory = fit(patterns, parameters=FAST, seed=0)
    with pytest.raises(ValueError):
        fit(patterns.to(torch.int32), parameters=FAST)
    with pytest.raises(ValueError):
        fit(torch.zeros((8, 4), dtype=torch.int64) + 16, parameters=FAST)
    with pytest.raises(ValueError):
        recall(memory, torch.tensor([0, 0], dtype=torch.int64), parameters=FAST)  # duplicate
    with pytest.raises(ValueError):
        recall(memory, torch.tensor([16], dtype=torch.int64), parameters=FAST)  # out of range
    with pytest.raises(ValueError):
        BCPNNHiddenParameters(hidden_per_module=0)
    with pytest.raises(ValueError):
        BCPNNHiddenParameters(alpha=0.0)
    with pytest.raises(ValueError):
        BCPNNHiddenParameters(n_features=15)  # not a perfect square
