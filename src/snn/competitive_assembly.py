"""Competitive hidden assemblies with a paired clean-output decoder.

Each assembly owns local input and output prototypes.  A winner-take-all circuit
selects the assembly with either normalized input overlap or a
feature-frequency-adjusted information score; only the winning assembly updates
its prototypes. The output prototype learns from the paired clean target. No
class label enters training or recall.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class CompetitiveAssemblyParameters:
    n_features: int = 196
    n_assemblies: int = 32
    presentations: int = 15000
    learning_rate: float = 0.02
    output_threshold: float = 0.5
    selection: str = "overlap"
    recall_winners: int = 1
    homeostatic_gain: float = 0.0
    homeostatic_rate: float = 0.001


@dataclass(frozen=True)
class CompetitiveAssemblyMemory:
    input_prototypes: Tensor
    output_prototypes: Tensor
    input_frequency: Tensor
    assembly_usage: Tensor


def _validate(activity: Tensor, name: str, n_features: int) -> None:
    if (
        activity.ndim != 2
        or activity.shape[0] == 0
        or activity.shape[1] != n_features
        or activity.dtype != torch.float64
        or activity.device.type != "cpu"
    ):
        raise ValueError(f"{name} must be a CPU float64 [examples, n_features] tensor")
    if torch.any((activity < 0.0) | (activity > 1.0)):
        raise ValueError(f"{name} entries must lie in [0, 1]")


def _scores(
    prototypes: Tensor,
    activity: Tensor,
    input_frequency: Tensor,
    *,
    selection: str,
    assembly_usage: Tensor | None = None,
    homeostatic_gain: float = 0.0,
) -> Tensor:
    """Return assembly evidence by overlap or feature-frequency adjustment."""
    if selection == "overlap":
        scores = (prototypes @ activity) / prototypes.sum(dim=1).clamp_min(1e-6).sqrt()
    elif selection == "information":
        scores = (
            torch.log(prototypes.clamp_min(1e-6)) - torch.log(input_frequency.clamp_min(1e-6))
        ) @ activity
    else:
        raise ValueError("selection must be 'overlap' or 'information'")
    if homeostatic_gain:
        if assembly_usage is None:
            raise ValueError("assembly_usage is required when homeostatic_gain is nonzero")
        relative_usage = (assembly_usage * assembly_usage.numel()).clamp_min(0.1)
        scores -= homeostatic_gain * torch.log(relative_usage)
    return scores


def _winner(
    prototypes: Tensor,
    activity: Tensor,
    input_frequency: Tensor,
    *,
    selection: str,
    assembly_usage: Tensor | None = None,
    homeostatic_gain: float = 0.0,
) -> int:
    """Choose the highest-evidence assembly."""
    return int(
        torch.argmax(
            _scores(
                prototypes,
                activity,
                input_frequency,
                selection=selection,
                assembly_usage=assembly_usage,
                homeostatic_gain=homeostatic_gain,
            )
        )
    )


def fit(
    inputs: Tensor,
    targets: Tensor,
    *,
    parameters: CompetitiveAssemblyParameters | None = None,
    seed: int = 0,
) -> CompetitiveAssemblyMemory:
    """Learn input assemblies and their paired clean-output prototypes online."""
    parameters = CompetitiveAssemblyParameters() if parameters is None else parameters
    if parameters.n_assemblies <= 0 or parameters.presentations <= 0:
        raise ValueError("n_assemblies and presentations must be positive")
    if not 0.0 < parameters.learning_rate <= 1.0:
        raise ValueError("learning_rate must be in (0, 1]")
    if not 0.0 <= parameters.output_threshold <= 1.0:
        raise ValueError("output_threshold must be in [0, 1]")
    if parameters.selection not in {"overlap", "information"}:
        raise ValueError("selection must be 'overlap' or 'information'")
    if parameters.recall_winners <= 0:
        raise ValueError("recall_winners must be positive")
    if parameters.homeostatic_gain < 0.0:
        raise ValueError("homeostatic_gain must be nonnegative")
    if not 0.0 < parameters.homeostatic_rate <= 1.0:
        raise ValueError("homeostatic_rate must be in (0, 1]")
    _validate(inputs, "inputs", parameters.n_features)
    _validate(targets, "targets", targets.shape[1] if targets.ndim == 2 else -1)
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("inputs and targets must have the same number of examples")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randperm(inputs.shape[0], generator=generator)[: parameters.n_assemblies]
    if initial.numel() < parameters.n_assemblies:
        initial = torch.randint(inputs.shape[0], (parameters.n_assemblies,), generator=generator)
    input_prototypes = inputs[initial].clone()
    output_prototypes = targets[initial].clone()
    input_frequency = inputs.mean(dim=0)
    assembly_usage = torch.full(
        (parameters.n_assemblies,), 1.0 / parameters.n_assemblies, dtype=torch.float64
    )
    for _ in range(parameters.presentations):
        index = int(torch.randint(inputs.shape[0], (1,), generator=generator))
        winner = _winner(
            input_prototypes,
            inputs[index],
            input_frequency,
            selection=parameters.selection,
            assembly_usage=assembly_usage,
            homeostatic_gain=parameters.homeostatic_gain,
        )
        input_prototypes[winner] += parameters.learning_rate * (
            inputs[index] - input_prototypes[winner]
        )
        output_prototypes[winner] += parameters.learning_rate * (
            targets[index] - output_prototypes[winner]
        )
        assembly_usage *= 1.0 - parameters.homeostatic_rate
        assembly_usage[winner] += parameters.homeostatic_rate
    return CompetitiveAssemblyMemory(
        input_prototypes, output_prototypes, input_frequency, assembly_usage
    )


def recall(
    memory: CompetitiveAssemblyMemory,
    cue: Tensor,
    *,
    parameters: CompetitiveAssemblyParameters | None = None,
) -> Tensor:
    """Select one learned assembly and return its thresholded output prototype."""
    parameters = CompetitiveAssemblyParameters() if parameters is None else parameters
    if cue.ndim != 1 or cue.numel() == 0 or cue.dtype != torch.int64 or cue.device.type != "cpu":
        raise ValueError("cue must be a nonempty CPU int64 vector")
    if torch.any((cue < 0) | (cue >= parameters.n_features)):
        raise ValueError("cue feature index outside the input population")
    if not 0 < parameters.recall_winners <= memory.input_prototypes.shape[0]:
        raise ValueError("recall_winners must not exceed the learned assembly count")
    activity = torch.zeros(parameters.n_features, dtype=torch.float64)
    activity[cue] = 1.0
    scores = _scores(
        memory.input_prototypes,
        activity,
        memory.input_frequency,
        selection=parameters.selection,
        assembly_usage=memory.assembly_usage,
        homeostatic_gain=parameters.homeostatic_gain,
    )
    winners = torch.topk(scores, parameters.recall_winners).indices
    weights = torch.softmax(scores[winners] - scores[winners].max(), dim=0)
    output = weights @ memory.output_prototypes[winners]
    return torch.nonzero(output >= parameters.output_threshold).flatten()
