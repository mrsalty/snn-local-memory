from itertools import combinations

import pytest
import torch

from snn.bcpnn_reconstruction import fit_paired, recall_paired
from snn.bcpnn_sparse import BCPNNSparseParameters, fit, recall

FAST = BCPNNSparseParameters(n_hidden=32, presentations=2000)


def arbitrary(count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.stack(
        [torch.randperm(16, generator=generator)[:4].sort().values for _ in range(count)]
    )


def test_fit_is_seed_deterministic():
    patterns = arbitrary(16, 0)
    first = fit(patterns, parameters=FAST, seed=0)
    second = fit(patterns, parameters=FAST, seed=0)
    other = fit(patterns, parameters=FAST, seed=1)
    assert torch.equal(first.p_hidden, second.p_hidden)
    assert torch.equal(first.theta, second.theta)
    assert not torch.equal(first.p_hidden, other.p_hidden)


def test_hidden_code_stays_sparse_and_multi_winner():
    patterns = arbitrary(16, 0)
    parameters = BCPNNSparseParameters()
    memory = fit(patterns, parameters=parameters, seed=0)
    # Mean hidden activity should track the target sparsity, not saturate.
    assert 0.5 * parameters.sparsity < float(memory.p_hidden.mean()) < 2.0 * parameters.sparsity
    # The code must not collapse onto a handful of always-on units.
    used = int((memory.p_hidden > 0.25 * parameters.sparsity).sum())
    assert used > parameters.n_hidden // 4


def test_recall_returns_the_cue_plus_a_fixed_sparsity_completion():
    patterns = arbitrary(16, 0)
    parameters = BCPNNSparseParameters()
    memory = fit(patterns, parameters=parameters, seed=0)
    cue = patterns[0][:2].clone()
    selected = recall(memory, cue, parameters=parameters, seed=0)
    assert selected.numel() == parameters.readout_k
    assert torch.equal(selected[torch.isin(selected, cue)].sort().values, cue.sort().values)


def test_recall_recovers_arbitrary_patterns_well_above_chance():
    patterns = arbitrary(32, 0)
    parameters = BCPNNSparseParameters()
    memory = fit(patterns, parameters=parameters, seed=0)
    hits = total = 0
    for pattern_id in range(patterns.shape[0]):
        for first in range(4):
            for second in range(first + 1, 4):
                cue = patterns[pattern_id][[first, second]].clone()
                predicted = set(recall(memory, cue, parameters=parameters, seed=0).tolist())
                withheld = set(cue.tolist())
                expected = set(patterns[pattern_id].tolist()) - withheld
                hits += int(predicted - withheld == expected)
                total += 1
    assert hits / total > 0.5


def unambiguous_cues(patterns: torch.Tensor) -> list[tuple[int, torch.Tensor]]:
    owners: dict[tuple[int, ...], list[int]] = {}
    for pattern_id, pattern in enumerate(patterns):
        for pair in combinations(pattern.tolist(), 2):
            owners.setdefault(pair, []).append(pattern_id)
    return [
        (pattern_id, torch.tensor(list(pair), dtype=torch.int64))
        for pair, ids in owners.items()
        if len(ids) == 1
        for pattern_id in ids
    ]


def test_threshold_readout_has_a_network_decided_size():
    patterns = arbitrary(16, 0)
    parameters = BCPNNSparseParameters(n_hidden=32, presentations=2000, readout_mode="threshold")
    memory = fit(patterns, parameters=parameters, seed=0)
    cue = patterns[0][:2].clone()
    selected = recall(memory, cue, parameters=parameters, seed=0)
    # The cardinality is the network's decision, not a supplied constant.
    assert 0 < selected.numel() <= parameters.n_features
    assert torch.unique(selected).numel() == selected.numel()


def test_threshold_readout_recovers_patterns_above_chance():
    patterns = arbitrary(32, 0)
    parameters = BCPNNSparseParameters(n_hidden=256, readout_mode="threshold")
    memory = fit(patterns, parameters=parameters, seed=0)
    hits = total = 0
    for pattern_id, cue in unambiguous_cues(patterns):
        withheld = set(cue.tolist())
        predicted = set(recall(memory, cue, parameters=parameters, seed=0).tolist())
        expected = set(patterns[pattern_id].tolist())
        hits += int((predicted - withheld) == (expected - withheld))
        total += 1
    assert hits / total > 0.5


def test_invalid_inputs_are_rejected():
    patterns = arbitrary(16, 0)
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
        BCPNNSparseParameters(sparsity=0.0)
    with pytest.raises(ValueError):
        BCPNNSparseParameters(beta=-1.0)
    with pytest.raises(ValueError):
        BCPNNSparseParameters(readout_k=17)
    with pytest.raises(ValueError):
        BCPNNSparseParameters(readout_mode="nonsense")
    with pytest.raises(ValueError):
        BCPNNSparseParameters(readout_threshold=float("inf"))
    with pytest.raises(ValueError):
        recall(memory, torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64), parameters=FAST)


def test_paired_reconstruction_is_seed_deterministic_and_returns_valid_features():
    patterns = arbitrary(8, 3)
    inputs = torch.zeros((patterns.shape[0], 16), dtype=torch.float64)
    inputs.scatter_(1, patterns, 1.0)
    parameters = BCPNNSparseParameters(n_hidden=32, presentations=2000, readout_mode="threshold")
    first = fit_paired(inputs, inputs, parameters=parameters, seed=5)
    second = fit_paired(inputs, inputs, parameters=parameters, seed=5)
    assert torch.equal(first.p_output_hidden, second.p_output_hidden)
    selected = recall_paired(first, patterns[0][:2], parameters=parameters, seed=5)
    assert selected.numel() > 0
    assert torch.unique(selected).numel() == selected.numel()
    assert int(selected.max()) < 16


def test_paired_reconstruction_competition_reduces_or_preserves_output_size():
    patterns = arbitrary(8, 4)
    inputs = torch.zeros((patterns.shape[0], 16), dtype=torch.float64)
    inputs.scatter_(1, patterns, 1.0)
    parameters = BCPNNSparseParameters(n_hidden=32, presentations=2000, readout_mode="threshold")
    memory = fit_paired(inputs, inputs, parameters=parameters, seed=6)
    plain = recall_paired(memory, patterns[0][:2], parameters=parameters, seed=6)
    competed = recall_paired(
        memory, patterns[0][:2], parameters=parameters, seed=6, competition_gain=1.0
    )
    assert competed.numel() <= plain.numel()
