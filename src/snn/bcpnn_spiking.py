"""Experiment 007: a self-contained spiking BCPNN associative memory.

This is a different model class from the LIF circuit in :mod:`snn.lif` and
:mod:`snn.network`.  Its units emit stochastic Poisson spikes and compete inside
fixed feature modules, so it does not reuse LIF membrane dynamics, the sparse
E/I edge list or the M2 plasticity rules.  It isolates the published
Bayesian-Hebbian BCPNN association rule with modular competition on the
project's eight grid patterns.

The published BCPNNSim system (Ravichandran, Lansner & Herman, 2024) is larger:
modular input/hidden/reconstruction populations, activity-dependent structural
rewiring and MNIST.  This module implements only the ingredients needed to test
association learning and cue completion on the existing task, and it makes no
reproduction claim.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class BCPNNParameters:
    """Scalar configuration for the spiking BCPNN.

    ``module_size`` features form one competing module; on the 4x4 grid each of
    the four diagonals holds exactly one active feature of every row/column
    pattern.  ``presentations`` full-pattern presentations drive the local
    marginal/joint traces, ``spike_rate`` is the expected Poisson spikes per
    active unit per presentation, and ``steps`` recall steps are averaged into
    the readout.  ``cue_steps`` is how many of those steps hold the cue before
    releasing it for the post-cue persistence measurement, and ``temperature``
    scales the soft winner-take-all within a module.

    ``negative_gain`` and ``rare_pair_floor`` are the experiment-008 capacity
    levers and default to no-ops.  ``negative_gain`` multiplies every negative
    effective weight to sharpen suppression (a uniform shift would cancel inside
    the soft winner-take-all, so the lever must scale rather than offset).
    ``rare_pair_floor`` treats any pair whose joint probability is below it as
    non-associated, forcing the effective weight to its negative floor.
    """

    n_features: int = 16
    module_size: int = 4
    presentations: int = 4096
    spike_rate: float = 10.0
    steps: int = 40
    cue_steps: int = 12
    temperature: float = 1.0
    epsilon: float = 1e-6
    negative_gain: float = 1.0
    rare_pair_floor: float = 0.0

    def __post_init__(self) -> None:
        for name in ("n_features", "module_size", "presentations", "steps", "cue_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_features % self.module_size:
            raise ValueError("n_features must divide evenly into module_size")
        if self.cue_steps >= self.steps:
            raise ValueError("cue_steps must be smaller than steps")
        for name in ("spike_rate", "temperature", "epsilon"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.negative_gain) or self.negative_gain < 1.0:
            raise ValueError("negative_gain must be finite and at least 1.0")
        if not math.isfinite(self.rare_pair_floor) or not 0.0 <= self.rare_pair_floor < 1.0:
            raise ValueError("rare_pair_floor must be in [0, 1)")


@dataclass(frozen=True)
class BCPNNSpikingMemory:
    """Local marginal/joint activity traces and their derived effective weights.

    ``marginal[i]`` is feature ``i``'s estimated activity probability,
    ``joint[i, j]`` the estimated co-activity probability of the pair,
    ``weight[i, j] = log(joint / (marginal_i * marginal_j))`` the effective
    connection and ``bias[i]`` the Bernoulli log-odds of the marginal.
    ``modules`` is the fixed ``[modules, module_size]`` competition partition.
    """

    marginal: Tensor
    joint: Tensor
    weight: Tensor
    bias: Tensor
    modules: Tensor

    @property
    def n_features(self) -> int:
        return self.marginal.numel()


def grid_module_partition(n_features: int = 16) -> Tensor:
    """Group the grid features into the mutually exclusive diagonals.

    Feature ``r * side + c`` joins module ``(r - c) mod side``.  Two features on
    the same diagonal never share a row or a column, so they never co-occur in
    the eight row/column patterns, while features on different diagonals do.
    This fixed partition supplies BCPNN's competition structure; it is part of
    the architecture and is not learned from the patterns.
    """
    side = math.isqrt(n_features)
    if side * side != n_features:
        raise ValueError("n_features must be a perfect square for the grid partition")
    rows = torch.arange(side, dtype=torch.int64).reshape(-1, 1)
    cols = torch.arange(side, dtype=torch.int64).reshape(1, -1)
    diagonal = (rows - cols) % side
    grid = torch.arange(n_features, dtype=torch.int64).reshape(side, side)
    return torch.stack([grid[diagonal == value].flatten() for value in range(side)])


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


def fit(
    patterns: Tensor,
    *,
    parameters: BCPNNParameters | None = None,
    seed: int = 0,
) -> BCPNNSpikingMemory:
    """Estimate marginal/joint activity probabilities from Poisson-spiked patterns.

    Each presentation samples ``Poisson(spike_rate)`` spikes for every feature of
    the presented pattern and none for the others.  A feature counts as active in
    a presentation when it emitted at least one spike; with a high ``spike_rate``
    this reproduces the pattern's binary activity while keeping spike generation
    stochastic.  The marginal trace is the mean active probability of each
    feature and the joint trace the mean co-active probability of each pair, both
    estimated locally from spikes only.  No pattern label, target answer or
    global activity measure enters the estimate.  ``negative_gain`` and
    ``rare_pair_floor`` post-process the derived weights as the experiment-008
    levers; their defaults leave the estimate unchanged.
    """
    parameters = BCPNNParameters() if parameters is None else parameters
    _validate_patterns(patterns, parameters.n_features)
    active = torch.zeros((patterns.shape[0], parameters.n_features), dtype=torch.bool)
    active.scatter_(1, patterns, True)
    return _fit_activity(active, parameters, seed)


def fit_binary(
    activity: Tensor,
    *,
    parameters: BCPNNParameters | None = None,
    seed: int = 0,
) -> BCPNNSpikingMemory:
    """Estimate the same probabilities from a ``[patterns, features]`` 0/1 matrix.

    Use this instead of :func:`fit` when stored patterns have different numbers of
    active features and so cannot share a single index tensor.
    """
    parameters = BCPNNParameters() if parameters is None else parameters
    if (
        activity.ndim != 2
        or activity.shape[0] == 0
        or activity.shape[1] != parameters.n_features
        or activity.device.type != "cpu"
    ):
        raise ValueError("activity must be a CPU [patterns, n_features] tensor")
    if torch.any((activity < 0.0) | (activity > 1.0)):
        raise ValueError("activity entries must lie in [0, 1]")
    return _fit_activity(activity.to(torch.bool), parameters, seed)


def _fit_activity(
    active: Tensor, parameters: BCPNNParameters, seed: int
) -> BCPNNSpikingMemory:
    """Shared estimator; ``active`` is a boolean ``[patterns, features]`` matrix."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randint(active.shape[0], (parameters.presentations,), generator=generator)
    rate = active[order].to(torch.float64) * parameters.spike_rate
    spikes = (torch.poisson(rate, generator=generator) > 0).to(torch.float64)
    marginal = spikes.mean(dim=0).clamp(parameters.epsilon, 1.0 - parameters.epsilon)
    joint = (spikes.T @ spikes / spikes.shape[0]).clamp_min(parameters.epsilon)
    if parameters.rare_pair_floor > 0.0:
        off_diagonal = ~torch.eye(parameters.n_features, dtype=torch.bool)
        rare = (joint < parameters.rare_pair_floor) & off_diagonal
        joint = torch.where(rare, torch.full_like(joint, parameters.epsilon), joint)
    weight = torch.log(joint / torch.outer(marginal, marginal))
    if parameters.negative_gain != 1.0:
        weight = torch.where(weight < 0.0, weight * parameters.negative_gain, weight)
    weight.fill_diagonal_(0.0)
    bias = torch.log(marginal / (1.0 - marginal))
    return BCPNNSpikingMemory(
        marginal, joint, weight, bias, grid_module_partition(parameters.n_features)
    )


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


def _run_recall(
    memory: BCPNNSpikingMemory,
    cue: Tensor,
    *,
    clamp_steps: int,
    parameters: BCPNNParameters,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Simulate recall, holding the cue for ``clamp_steps`` steps.

    Returns the mean active probability of each feature during the held phase and
    during the remaining free phase.  When ``clamp_steps`` equals
    ``parameters.steps`` the free phase is empty and its mean is zero.
    """
    clamped = torch.zeros(memory.n_features, dtype=torch.bool)
    clamped[cue] = True
    activity = torch.zeros(memory.n_features, dtype=torch.float64)
    activity[clamped] = 1.0
    held_sum = torch.zeros(memory.n_features, dtype=torch.float64)
    free_sum = torch.zeros(memory.n_features, dtype=torch.float64)
    free_steps = 0
    for step in range(parameters.steps):
        support = memory.bias + memory.weight @ activity
        probability = torch.empty_like(support)
        for module in memory.modules:
            probability[module] = torch.softmax(support[module] / parameters.temperature, dim=0)
        held = step < clamp_steps
        if held:
            probability[clamped] = 1.0
        spikes = (torch.poisson(probability * parameters.spike_rate, generator=generator) > 0).to(
            torch.float64
        )
        activity = spikes
        if held:
            activity[clamped] = 1.0
            held_sum = held_sum + activity
        else:
            free_sum = free_sum + activity
            free_steps += 1
    held_mean = held_sum / clamp_steps
    if free_steps:
        return held_mean, free_sum / free_steps
    return held_mean, torch.zeros(memory.n_features, dtype=torch.float64)


def recall(
    memory: BCPNNSpikingMemory,
    cue: Tensor,
    *,
    parameters: BCPNNParameters | None = None,
    seed: int = 0,
) -> Tensor:
    """Clamp cue features and average Poisson spike activity over recall steps.

    Cue features are held active for every step.  Every other feature receives the
    BCPNN support ``bias + weight @ activity``, competes through a soft
    winner-take-all within its module and emits Poisson spikes that drive the next
    step.  The returned vector is the mean active probability of each feature; a
    feature is read out as recalled when that value is at least 0.5.  Only cue
    membership and local activity enter this loop.
    """
    parameters = BCPNNParameters() if parameters is None else parameters
    _validate_cue(cue, memory.n_features)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    held, _ = _run_recall(
        memory, cue, clamp_steps=parameters.steps, parameters=parameters, generator=generator
    )
    return held


def recall_with_persistence(
    memory: BCPNNSpikingMemory,
    cue: Tensor,
    *,
    parameters: BCPNNParameters | None = None,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """Score cue-time completion and post-cue persistence separately.

    The cue is held for ``parameters.cue_steps`` steps and then released, so the
    remaining steps test whether the recruited pattern sustains itself through
    recurrence alone.  Returns ``(cue_time, post_cue)`` mean activity vectors; the
    design note asks for these two scores to be reported together.
    """
    parameters = BCPNNParameters() if parameters is None else parameters
    _validate_cue(cue, memory.n_features)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return _run_recall(
        memory, cue, clamp_steps=parameters.cue_steps, parameters=parameters, generator=generator
    )
