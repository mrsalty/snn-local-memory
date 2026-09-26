import pytest
import torch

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
        recall(memory, torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64), parameters=FAST)
