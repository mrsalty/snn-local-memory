import torch

from snn.competitive_assembly import (
    CompetitiveAssemblyMemory,
    CompetitiveAssemblyParameters,
    _winner,
    fit,
    recall,
)


def test_competitive_assembly_is_deterministic_and_reconstructs_known_clusters():
    inputs = torch.tensor(
        [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]],
        dtype=torch.float64,
    )
    targets = inputs.clone()
    parameters = CompetitiveAssemblyParameters(n_features=4, n_assemblies=2, presentations=300)
    first = fit(inputs, targets, parameters=parameters, seed=2)
    second = fit(inputs, targets, parameters=parameters, seed=2)
    assert torch.equal(first.input_prototypes, second.input_prototypes)
    predicted = recall(first, torch.tensor([0], dtype=torch.int64), parameters=parameters)
    assert set(predicted.tolist()) == {0, 1}


def test_information_selection_downweights_a_common_cue_feature():
    prototypes = torch.tensor([[1.0, 0.6, 0.1], [0.69, 0.9, 0.1]], dtype=torch.float64)
    cue = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    frequency = torch.tensor([0.9, 0.2, 0.1], dtype=torch.float64)
    assert _winner(prototypes, cue, frequency, selection="overlap") == 0
    assert _winner(prototypes, cue, frequency, selection="information") == 1


def test_sparse_multiwinner_recall_combines_top_assembly_outputs():
    memory = CompetitiveAssemblyMemory(
        input_prototypes=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
        output_prototypes=torch.tensor([[0.9, 0.0], [0.0, 0.9]], dtype=torch.float64),
        input_frequency=torch.tensor([0.5, 0.5], dtype=torch.float64),
        assembly_usage=torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    cue = torch.tensor([0, 1], dtype=torch.int64)
    one = CompetitiveAssemblyParameters(n_features=2, n_assemblies=2, output_threshold=0.4)
    two = CompetitiveAssemblyParameters(
        n_features=2, n_assemblies=2, output_threshold=0.4, recall_winners=2
    )
    assert recall(memory, cue, parameters=one).tolist() == [0]
    assert recall(memory, cue, parameters=two).tolist() == [0, 1]


def test_homeostatic_gain_penalizes_a_frequently_used_assembly():
    prototypes = torch.tensor([[1.0, 0.0], [0.9, 0.0]], dtype=torch.float64)
    cue = torch.tensor([1.0, 0.0], dtype=torch.float64)
    frequency = torch.tensor([0.5, 0.5], dtype=torch.float64)
    usage = torch.tensor([0.9, 0.1], dtype=torch.float64)
    assert _winner(prototypes, cue, frequency, selection="overlap") == 0
    assert (
        _winner(
            prototypes,
            cue,
            frequency,
            selection="overlap",
            assembly_usage=usage,
            homeostatic_gain=0.5,
        )
        == 1
    )
