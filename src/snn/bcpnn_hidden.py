"""Experiment 009: a modular hidden population for the spiking BCPNN.

This adds a learned hidden layer to experiment 007.  Each grid-diagonal module
gets ``hidden_per_module`` competing units; a soft winner-take-all picks one
winner per module, and the input->hidden weights are learned online by the same
Bayesian-Hebbian log-ratio rule as :mod:`snn.bcpnn_spiking`.  The hidden code
separates patterns that share a feature, which the one-unit-per-feature model of
007 cannot do.

This is a different model class from the LIF circuit in :mod:`snn.lif` and
:mod:`snn.network`, and it does not import it.  It also does not implement the
published system's recurrent hidden connections, reconstruction population or
structural rewiring; the association here is carried entirely by the learned
input->hidden code and its read-out.  See
``docs/experiments/009_bcpnn_hidden.md``.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .bcpnn_spiking import grid_module_partition


@dataclass(frozen=True)
class BCPNNHiddenParameters:
    """Scalar configuration for the modular hidden population.

    ``hidden_per_module`` units compete inside each of the four grid-diagonal
    modules.  ``presentations`` online pattern presentations drive the local
    traces with per-presentation rate ``alpha``; ``spike_rate`` is the expected
    Poisson spikes per active hidden unit; ``temperature`` scales the soft
    winner-take-all; ``readout_trials`` Poisson samples are averaged for the
    read-out.
    """

    n_features: int = 16
    hidden_per_module: int = 32
    presentations: int = 12000
    alpha: float = 0.01
    spike_rate: float = 10.0
    temperature: float = 1.0
    readout_trials: int = 8
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("n_features", "hidden_per_module", "presentations", "readout_trials"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        side = math.isqrt(self.n_features)
        if side * side != self.n_features:
            raise ValueError("n_features must be a perfect square for the grid partition")
        if not math.isfinite(self.alpha) or not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be finite and in (0, 1]")
        for name in ("spike_rate", "temperature", "epsilon"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class BCPNNHiddenMemory:
    """Learned input/ hidden marginals, their joint, and the module partition.

    ``p_input[i]`` is feature ``i``'s activity probability, ``p_hidden[h]`` hidden
    unit ``h``'s, and ``p_joint[h, i]`` their co-activity.  Hidden unit ``h``
    belongs to module ``h // hidden_per_module``.
    """

    p_input: Tensor
    p_hidden: Tensor
    p_joint: Tensor
    modules: Tensor
    hidden_per_module: int

    @property
    def n_features(self) -> int:
        return self.p_input.numel()

    @property
    def n_hidden(self) -> int:
        return self.p_hidden.numel()

    @property
    def hidden_module(self) -> Tensor:
        return torch.arange(self.n_hidden) // self.hidden_per_module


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


def _module_softmax(
    support: Tensor, module_id: Tensor, n_modules: int, temperature: float
) -> Tensor:
    """Soft winner-take-all inside each group of ``module_id``."""
    probability = torch.empty_like(support)
    for d in range(n_modules):
        mask = module_id == d
        probability[mask] = torch.softmax(support[mask] / temperature, dim=0)
    return probability


def _validate_partition(modules: Tensor, n_features: int) -> None:
    if (
        modules.ndim != 2
        or modules.numel() != n_features
        or modules.dtype != torch.int64
        or modules.device.type != "cpu"
    ):
        raise ValueError("modules must be a CPU int64 [modules, module_size] cover of all features")
    flat = modules.flatten()
    if torch.unique(flat).numel() != flat.numel():
        raise ValueError("modules must be disjoint")
    if torch.any((flat < 0) | (flat >= n_features)):
        raise ValueError("module feature index outside the population")


def _weights(memory: BCPNNHiddenMemory) -> Tensor:
    """Input->hidden effective weights ``log(p_joint / (p_input p_hidden))``."""
    return torch.log(memory.p_joint / (memory.p_hidden[:, None] * memory.p_input[None, :]))


def fit(
    patterns: Tensor,
    *,
    parameters: BCPNNHiddenParameters | None = None,
    modules: Tensor | None = None,
    seed: int = 0,
) -> BCPNNHiddenMemory:
    """Learn a modular hidden code online from full-pattern presentations.

    Each presentation clamps the pattern's features, computes the hidden support
    with the current weights, picks one winner per module through a soft
    winner-take-all, samples Poisson spikes and updates the local input, hidden
    and joint traces.  No label, target answer or global activity measure enters
    the update.  The traces are clamped to keep the log-ratio weights finite.

    ``modules`` overrides the default grid-diagonal partition so the competition
    structure can be a fixed cover that is not derived from the task.  It must be
    a disjoint ``[modules, module_size]`` cover of every feature index.
    """
    parameters = BCPNNHiddenParameters() if parameters is None else parameters
    _validate_patterns(patterns, parameters.n_features)
    if modules is None:
        modules = grid_module_partition(parameters.n_features)
    _validate_partition(modules, parameters.n_features)
    n_modules = modules.shape[0]
    hidden = parameters.hidden_per_module
    n_hidden = n_modules * hidden
    epsilon = parameters.epsilon
    generator = torch.Generator(device="cpu").manual_seed(seed)
    active = torch.zeros((patterns.shape[0], parameters.n_features), dtype=torch.float64)
    active.scatter_(1, patterns, 1.0)
    p_input = torch.full((parameters.n_features,), 0.5, dtype=torch.float64)
    p_hidden = torch.full((n_hidden,), 1.0 / hidden, dtype=torch.float64)
    w_init = 0.1 * torch.randn(
        n_hidden, parameters.n_features, generator=generator, dtype=torch.float64
    )
    p_joint = (p_hidden[:, None] * p_input[None, :]).clamp_min(epsilon) * torch.exp(w_init)
    module_id = torch.arange(n_hidden) // hidden
    for _ in range(parameters.presentations):
        activity = active[int(torch.randint(patterns.shape[0], (1,), generator=generator))]
        w_in = torch.log(p_joint / (p_hidden[:, None] * p_input[None, :]))
        support = torch.log(p_hidden / (1.0 - p_hidden)) + w_in @ activity
        probability = _module_softmax(support, module_id, n_modules, parameters.temperature)
        spikes = (torch.poisson(probability * parameters.spike_rate, generator=generator) > 0).to(
            torch.float64
        )
        p_hidden = (p_hidden + parameters.alpha * (spikes - p_hidden)).clamp(epsilon, 1.0 - epsilon)
        joint_update = spikes[:, None] * activity[None, :] - p_joint
        p_joint = (p_joint + parameters.alpha * joint_update).clamp_min(epsilon)
        p_input = (p_input + parameters.alpha * (activity - p_input)).clamp(epsilon, 1.0 - epsilon)
    return BCPNNHiddenMemory(p_input, p_hidden, p_joint, modules, hidden)


def recall(
    memory: BCPNNHiddenMemory,
    cue: Tensor,
    *,
    parameters: BCPNNHiddenParameters | None = None,
    seed: int = 0,
) -> Tensor:
    """Clamp the cue and return the selected feature indices.

    The cue drives the hidden layer; ``readout_trials`` Poisson samples give a
    mean hidden activity; feature ``i`` then scores its BCPNN log-odds given that
    activity, and a winner-take-all inside each feature module selects one
    feature.  The read-out is discrete, so this returns sorted feature indices
    rather than a thresholded score vector.
    """
    parameters = BCPNNHiddenParameters() if parameters is None else parameters
    _validate_cue(cue, memory.n_features)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    modules = memory.modules
    n_modules = modules.shape[0]
    feature_module = torch.empty(memory.n_features, dtype=torch.int64)
    for d in range(n_modules):
        feature_module[modules[d]] = d
    w_in = _weights(memory)
    a_input = torch.zeros(memory.n_features, dtype=torch.float64)
    a_input[cue] = 1.0
    support = torch.log(memory.p_hidden / (1.0 - memory.p_hidden)) + w_in @ a_input
    probability = _module_softmax(
        support, memory.hidden_module, n_modules, parameters.temperature
    )
    hidden_activity = torch.zeros(memory.n_hidden, dtype=torch.float64)
    for _ in range(parameters.readout_trials):
        spikes = (torch.poisson(probability * parameters.spike_rate, generator=generator) > 0).to(
            torch.float64
        )
        hidden_activity = hidden_activity + spikes
    hidden_activity = hidden_activity / parameters.readout_trials
    feature_support = torch.log(memory.p_input / (1.0 - memory.p_input)) + w_in.T @ hidden_activity
    selected = []
    for d in range(n_modules):
        mask = feature_module == d
        selected.append(torch.nonzero(mask).flatten()[torch.argmax(feature_support[mask])])
    return torch.stack(selected).sort().values
