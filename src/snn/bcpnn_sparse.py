"""Experiment 011: sparse multi-winner BCPNN code with a general read-out.

Experiments 009 and 010 showed that the modular one-winner-per-module
code cannot represent arbitrary sparse patterns: only 10-17% of patterns were
representable and exact completion on unshaped data fell to 0.09-0.12.  This
module replaces that competition with:

- a **sparse multi-winner hidden code** — independent BCPNN units whose activity is
  held at a target sparsity by a per-unit homeostatic threshold, so any number of
  units may be active; and
- a **general read-out** — a threshold/rank read-out over the feature log-odds
  that emits a variable-size feature set instead of one feature per module.

It is a different model class from the LIF circuit in :mod:`snn.lif` and
:mod:`snn.network`, and it does not import it.  See
``docs/experiments/011_bcpnn_sparse.md``.
"""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor


@dataclass(frozen=True)
class BCPNNSparseParameters:
    """Scalar configuration for the sparse-code BCPNN.

    ``n_hidden`` independent units are held at ``sparsity`` mean activity by a
    per-unit homeostatic threshold ``theta``; ``presentations`` online
    presentations drive the local traces with rate ``alpha`` and homeostatic rate
    ``beta``.  ``readout_mode`` selects the read-out: ``"rank"`` keeps the cue and
    fills in the ``readout_k - |cue|`` highest-scoring features, which *supplies*
    the pattern cardinality; ``"threshold"`` is cardinality-free and simply calls
    every feature above ``readout_threshold`` active.  ``readout_trials`` Poisson
    samples are averaged.
    """

    n_features: int = 16
    n_hidden: int = 64
    sparsity: float = 0.04
    presentations: int = 15000
    alpha: float = 0.01
    beta: float = 0.01
    spike_rate: float = 10.0
    temperature: float = 1.0
    readout_mode: Literal["rank", "threshold"] = "rank"
    readout_k: int = 4
    readout_threshold: float = -1.0
    readout_trials: int = 8
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("n_features", "n_hidden", "presentations", "readout_k", "readout_trials"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.readout_k > self.n_features:
            raise ValueError("readout_k cannot exceed n_features")
        if self.readout_mode not in ("rank", "threshold"):
            raise ValueError("readout_mode must be 'rank' or 'threshold'")
        if not math.isfinite(self.readout_threshold):
            raise ValueError("readout_threshold must be finite")
        if not math.isfinite(self.sparsity) or not 0.0 < self.sparsity < 1.0:
            raise ValueError("sparsity must be finite and in (0, 1)")
        if not math.isfinite(self.alpha) or not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be finite and in (0, 1]")
        if not math.isfinite(self.beta) or self.beta < 0.0:
            raise ValueError("beta must be finite and nonnegative")
        for name in ("spike_rate", "temperature", "epsilon"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class BCPNNSparseMemory:
    """Learned input/hidden marginals, their joint, and the homeostatic thresholds."""

    p_input: Tensor
    p_hidden: Tensor
    p_joint: Tensor
    theta: Tensor

    @property
    def n_features(self) -> int:
        return self.p_input.numel()

    @property
    def n_hidden(self) -> int:
        return self.p_hidden.numel()


def _validate_patterns(patterns: Tensor, n_features: int) -> None:
    if (
        patterns.ndim != 2
        or patterns.shape[0] == 0
        or patterns.shape[1] == 0
        or patterns.dtype != torch.int64
        or patterns.device.type != "cpu"
    ):
        raise ValueError("patterns must be a nonempty CPU int64 [patterns, features] tensor")
    if torch.any((patterns < 0) | (patterns >= n_features)):
        raise ValueError("pattern feature index outside the population")


def _validate_cue(cue: Tensor, n_features: int) -> None:
    if (
        cue.ndim != 1
        or cue.numel() == 0
        or cue.dtype != torch.int64
        or cue.device.type != "cpu"
    ):
        raise ValueError("cue must be a nonempty CPU int64 vector")
    if torch.any((cue < 0) | (cue >= n_features)):
        raise ValueError("cue feature index outside the population")
    if torch.unique(cue).numel() != cue.numel():
        raise ValueError("cue features must be unique")


def _weights(memory: BCPNNSparseMemory) -> Tensor:
    """Effective input->hidden weights ``log(p_joint / (p_input p_hidden))``."""
    return torch.log(memory.p_joint / (memory.p_hidden[:, None] * memory.p_input[None, :]))


def fit(
    patterns: Tensor,
    *,
    parameters: BCPNNSparseParameters | None = None,
    seed: int = 0,
) -> BCPNNSparseMemory:
    """Learn a sparse multi-winner hidden code online from full patterns.

    Each presentation clamps the pattern's features, computes each hidden unit's
    BCPNN support, samples Poisson spikes from a sigmoid activation, and updates
    the local input, hidden and joint traces.  A per-unit homeostatic threshold
    ``theta`` is nudged by ``beta * (spike - sparsity)`` so that a unit that fires
    above its target has its activation lowered, which keeps the code sparse
    without forcing a single winner.  Every update is local to one unit or one
    synapse; no label, target answer or global activity measure is used.
    """
    parameters = BCPNNSparseParameters() if parameters is None else parameters
    _validate_patterns(patterns, parameters.n_features)
    activity = torch.zeros((patterns.shape[0], parameters.n_features), dtype=torch.float64)
    activity.scatter_(1, patterns, 1.0)
    return fit_binary(activity, parameters=parameters, seed=seed)


def fit_binary(
    activity: Tensor,
    *,
    parameters: BCPNNSparseParameters | None = None,
    seed: int = 0,
) -> BCPNNSparseMemory:
    """Learn from a ``[patterns, features]`` 0/1 activity matrix.

    Use this instead of :func:`fit` when stored patterns have different numbers of
    active features and so cannot share a single index tensor.
    """
    parameters = BCPNNSparseParameters() if parameters is None else parameters
    if (
        activity.ndim != 2
        or activity.shape[0] == 0
        or activity.shape[1] != parameters.n_features
        or activity.dtype != torch.float64
        or activity.device.type != "cpu"
    ):
        raise ValueError("activity must be a CPU float64 [patterns, n_features] tensor")
    if torch.any((activity < 0.0) | (activity > 1.0)):
        raise ValueError("activity entries must lie in [0, 1]")
    epsilon = parameters.epsilon
    generator = torch.Generator(device="cpu").manual_seed(seed)
    p_input = torch.full((parameters.n_features,), 0.5, dtype=torch.float64)
    p_hidden = torch.full((parameters.n_hidden,), parameters.sparsity, dtype=torch.float64)
    w_init = 0.5 * torch.randn(
        parameters.n_hidden, parameters.n_features, generator=generator, dtype=torch.float64
    )
    p_joint = (p_hidden[:, None] * p_input[None, :]).clamp_min(epsilon) * torch.exp(w_init)
    theta = torch.zeros(parameters.n_hidden, dtype=torch.float64)
    for _ in range(parameters.presentations):
        sample = activity[int(torch.randint(activity.shape[0], (1,), generator=generator))]
        w_in = torch.log(p_joint / (p_hidden[:, None] * p_input[None, :]))
        support = torch.log(p_hidden / (1.0 - p_hidden)) + w_in @ sample - theta
        probability = torch.sigmoid(support / parameters.temperature)
        spikes = (torch.poisson(probability * parameters.spike_rate, generator=generator) > 0).to(
            torch.float64
        )
        p_hidden = (p_hidden + parameters.alpha * (spikes - p_hidden)).clamp(epsilon, 1.0 - epsilon)
        joint_update = spikes[:, None] * sample[None, :] - p_joint
        p_joint = (p_joint + parameters.alpha * joint_update).clamp_min(epsilon)
        p_input = (p_input + parameters.alpha * (sample - p_input)).clamp(epsilon, 1.0 - epsilon)
        theta = theta + parameters.beta * (spikes - parameters.sparsity)
    return BCPNNSparseMemory(p_input, p_hidden, p_joint, theta)


def recall(
    memory: BCPNNSparseMemory,
    cue: Tensor,
    *,
    parameters: BCPNNSparseParameters | None = None,
    seed: int = 0,
) -> Tensor:
    """Complete a cue and return the predicted feature set.

    The cue drives the hidden code; ``readout_trials`` Poisson samples give a mean
    hidden activity; every feature then scores its BCPNN log-odds given that
    activity.  In ``"rank"`` mode the read-out keeps the given cue and fills in the
    ``readout_k - |cue|`` highest-scoring remaining features, so the result is
    always a full ``readout_k``-feature set and the network only decides the
    withheld features.  In ``"threshold"`` mode — the cardinality-free read-out —
    every feature scoring at or above ``readout_threshold`` is returned and the set
    size is decided by the network.  Both return sorted feature indices.
    """
    parameters = BCPNNSparseParameters() if parameters is None else parameters
    _validate_cue(cue, memory.n_features)
    if parameters.readout_mode == "rank" and parameters.readout_k < cue.numel():
        raise ValueError("readout_k must be at least the number of cue features")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    w_in = _weights(memory)
    a_input = torch.zeros(memory.n_features, dtype=torch.float64)
    a_input[cue] = 1.0
    support = torch.log(memory.p_hidden / (1.0 - memory.p_hidden)) + w_in @ a_input - memory.theta
    probability = torch.sigmoid(support / parameters.temperature)
    hidden_activity = torch.zeros(memory.n_hidden, dtype=torch.float64)
    for _ in range(parameters.readout_trials):
        spikes = (torch.poisson(probability * parameters.spike_rate, generator=generator) > 0).to(
            torch.float64
        )
        hidden_activity = hidden_activity + spikes
    hidden_activity = hidden_activity / parameters.readout_trials
    feature_support = torch.log(memory.p_input / (1.0 - memory.p_input)) + w_in.T @ hidden_activity
    if parameters.readout_mode == "threshold":
        return torch.nonzero(feature_support >= parameters.readout_threshold).flatten()
    free = torch.ones(memory.n_features, dtype=torch.bool)
    free[cue] = False
    need = parameters.readout_k - cue.numel()
    chosen = torch.nonzero(free).flatten()[torch.topk(feature_support[free], need).indices]
    return torch.cat((cue, chosen)).sort().values
