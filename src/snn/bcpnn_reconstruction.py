"""Paired sparse BCPNN encoder and reconstruction population.

The encoder learns from a binary input pattern and a sparse stochastic hidden
code.  A separate hidden-to-output BCPNN trace learns from the same hidden spikes
and a co-present output pattern.  This supports a controlled denoising experiment
where corrupted glyph inputs are paired with their clean glyph targets.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from snn.bcpnn_sparse import BCPNNSparseParameters


@dataclass(frozen=True)
class BCPNNReconstructionMemory:
    """Encoder, decoder, and homeostatic state for paired BCPNN learning."""

    p_input: Tensor
    p_hidden: Tensor
    p_input_hidden: Tensor
    p_output: Tensor
    p_output_hidden: Tensor
    p_output_joint: Tensor
    theta: Tensor


def _validate_activity(activity: Tensor, name: str, n_features: int) -> None:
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


def fit_paired(
    inputs: Tensor,
    targets: Tensor,
    *,
    parameters: BCPNNSparseParameters | None = None,
    seed: int = 0,
) -> BCPNNReconstructionMemory:
    """Learn local input-to-hidden and hidden-to-output traces from paired activity.

    The target population is clamped only while learning.  At recall, the input
    cue drives the hidden code and the learned decoder produces the output.  This
    is a paired denoising association, not unsupervised representation learning.
    """
    parameters = BCPNNSparseParameters() if parameters is None else parameters
    _validate_activity(inputs, "inputs", parameters.n_features)
    _validate_activity(targets, "targets", parameters.n_features)
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("inputs and targets must have the same number of examples")

    epsilon = parameters.epsilon
    generator = torch.Generator(device="cpu").manual_seed(seed)
    p_input = torch.full((parameters.n_features,), 0.5, dtype=torch.float64)
    p_output = torch.full((parameters.n_features,), 0.5, dtype=torch.float64)
    p_hidden = torch.full((parameters.n_hidden,), parameters.sparsity, dtype=torch.float64)
    input_init = 0.5 * torch.randn(
        parameters.n_hidden, parameters.n_features, generator=generator, dtype=torch.float64
    )
    output_init = 0.5 * torch.randn(
        parameters.n_hidden, parameters.n_features, generator=generator, dtype=torch.float64
    )
    p_input_hidden = (p_hidden[:, None] * p_input[None, :]).clamp_min(epsilon) * torch.exp(
        input_init
    )
    p_output_hidden = (p_hidden[:, None] * p_output[None, :]).clamp_min(epsilon) * torch.exp(
        output_init
    )
    p_output_joint = torch.outer(p_output, p_output).clamp_min(epsilon)
    theta = torch.zeros(parameters.n_hidden, dtype=torch.float64)

    for _ in range(parameters.presentations):
        index = int(torch.randint(inputs.shape[0], (1,), generator=generator))
        sample = inputs[index]
        target = targets[index]
        input_weights = torch.log(p_input_hidden / (p_hidden[:, None] * p_input[None, :]))
        support = torch.log(p_hidden / (1.0 - p_hidden)) + input_weights @ sample - theta
        probability = torch.sigmoid(support / parameters.temperature)
        spikes = (torch.poisson(probability * parameters.spike_rate, generator=generator) > 0).to(
            torch.float64
        )
        p_hidden = (p_hidden + parameters.alpha * (spikes - p_hidden)).clamp(epsilon, 1.0 - epsilon)
        p_input_hidden = (
            p_input_hidden + parameters.alpha * (spikes[:, None] * sample[None, :] - p_input_hidden)
        ).clamp_min(epsilon)
        p_output_hidden = (
            p_output_hidden
            + parameters.alpha * (spikes[:, None] * target[None, :] - p_output_hidden)
        ).clamp_min(epsilon)
        p_output_joint = (
            p_output_joint + parameters.alpha * (torch.outer(target, target) - p_output_joint)
        ).clamp_min(epsilon)
        p_input = (p_input + parameters.alpha * (sample - p_input)).clamp(epsilon, 1.0 - epsilon)
        p_output = (p_output + parameters.alpha * (target - p_output)).clamp(epsilon, 1.0 - epsilon)
        theta = theta + parameters.beta * (spikes - parameters.sparsity)

    return BCPNNReconstructionMemory(
        p_input, p_hidden, p_input_hidden, p_output, p_output_hidden, p_output_joint, theta
    )


def recall_paired(
    memory: BCPNNReconstructionMemory,
    cue: Tensor,
    *,
    parameters: BCPNNSparseParameters | None = None,
    seed: int = 0,
    competition_gain: float = 0.0,
    competition_steps: int = 4,
    output_recurrence_gain: float = 0.0,
    output_recurrence_steps: int = 4,
) -> Tensor:
    """Decode a cue through the learned hidden-to-output association.

    ``competition_gain`` activates a uniform inhibitory output population.  Its
    activity is the mean output activation and is subtracted from every output
    unit for ``competition_steps`` fixed-point updates.  This is a controlled
    gain-control ablation, not assembly-specific inhibition.
    """
    parameters = BCPNNSparseParameters() if parameters is None else parameters
    if cue.ndim != 1 or cue.numel() == 0 or cue.dtype != torch.int64 or cue.device.type != "cpu":
        raise ValueError("cue must be a nonempty CPU int64 vector")
    if torch.any((cue < 0) | (cue >= memory.p_input.numel())):
        raise ValueError("cue feature index outside the input population")
    if torch.unique(cue).numel() != cue.numel():
        raise ValueError("cue features must be unique")
    if competition_gain < 0.0:
        raise ValueError("competition_gain must be nonnegative")
    if isinstance(competition_steps, bool) or competition_steps <= 0:
        raise ValueError("competition_steps must be a positive integer")
    if output_recurrence_gain < 0.0:
        raise ValueError("output_recurrence_gain must be nonnegative")
    if isinstance(output_recurrence_steps, bool) or output_recurrence_steps <= 0:
        raise ValueError("output_recurrence_steps must be a positive integer")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    input_weights = torch.log(
        memory.p_input_hidden / (memory.p_hidden[:, None] * memory.p_input[None, :])
    )
    output_weights = torch.log(
        memory.p_output_hidden / (memory.p_hidden[:, None] * memory.p_output[None, :])
    )
    input_activity = torch.zeros(memory.p_input.numel(), dtype=torch.float64)
    input_activity[cue] = 1.0
    support = (
        torch.log(memory.p_hidden / (1.0 - memory.p_hidden))
        + input_weights @ input_activity
        - memory.theta
    )
    probability = torch.sigmoid(support / parameters.temperature)
    hidden_activity = torch.zeros(memory.p_hidden.numel(), dtype=torch.float64)
    for _ in range(parameters.readout_trials):
        spikes = (torch.poisson(probability * parameters.spike_rate, generator=generator) > 0).to(
            torch.float64
        )
        hidden_activity = hidden_activity + spikes
    hidden_activity = hidden_activity / parameters.readout_trials
    output_support = (
        torch.log(memory.p_output / (1.0 - memory.p_output)) + output_weights.T @ hidden_activity
    )
    output_recurrent_weights = torch.log(
        memory.p_output_joint / torch.outer(memory.p_output, memory.p_output)
    )
    output_recurrent_weights.fill_diagonal_(0.0)
    output_activity = torch.sigmoid(output_support)
    for _ in range(output_recurrence_steps):
        output_activity = torch.sigmoid(
            output_support + output_recurrence_gain * (output_recurrent_weights @ output_activity)
        )
    recurrent_support = output_recurrence_gain * (output_recurrent_weights @ output_activity)
    output_support = output_support + recurrent_support
    for _ in range(competition_steps):
        output_activity = torch.sigmoid(output_support - competition_gain * output_activity.mean())
    output_support = output_support - competition_gain * output_activity.mean()
    return torch.nonzero(output_support >= parameters.readout_threshold).flatten()
