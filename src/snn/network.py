"""M1: sparse fixed E/I synapses and delayed, current-driven recurrence.

No plasticity, feature identities or evaluation information enter this module.
Times are ms and weights increment resistance-scaled synaptic drive in mV.
"""

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from .lif import LIFParameters, LIFState, initial_state, step
from .plasticity import PlasticityParameters, PlasticityState, update


def _count(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Synapses:
    """Canonical edge list: sorted by target then source, without self/duplicate edges.

    IDs below n_exc are excitatory; all remaining IDs are inhibitory. Tensors
    remain caller-mutable: do not edit indices after construction. Weights are
    checked again at each step, but never changed by M1.
    """

    n_exc: int
    n_inh: int
    source: Tensor
    target: Tensor
    weight_mv: Tensor

    def __post_init__(self) -> None:
        _count(self.n_exc, "n_exc")
        _count(self.n_inh, "n_inh")
        if self.n_neurons == 0:
            raise ValueError("at least one neuron is required")
        for index in (self.source, self.target):
            if index.device.type != "cpu" or index.dtype != torch.int64 or index.ndim != 1:
                raise ValueError("edge indices must be CPU int64 vectors")
        if self.source.shape != self.target.shape:
            raise ValueError("source and target must have the same shape")
        if any(
            torch.any((index < 0) | (index >= self.n_neurons))
            for index in (self.source, self.target)
        ):
            raise ValueError("edge index outside the neuron population")
        if torch.any(self.source == self.target):
            raise ValueError("self-connections are not supported")
        keys = self.target * self.n_neurons + self.source
        if torch.any(keys[1:] <= keys[:-1]):
            raise ValueError("edges must be unique and sorted by target then source")
        self.validate_weights()

    @property
    def n_neurons(self) -> int:
        return self.n_exc + self.n_inh

    def validate_weights(self) -> None:
        self.validate_weight_values(self.weight_mv)

    def validate_weight_values(self, weights: Tensor) -> None:
        """Validate an alternate edge-aligned weight vector without mutating it."""
        if (
            weights.device.type != "cpu"
            or weights.dtype != self.weight_mv.dtype
            or weights.shape != self.source.shape
        ):
            raise ValueError("weights must be a CPU vector matching the topology dtype and edges")
        if weights.requires_grad or not torch.isfinite(weights).all():
            raise ValueError("weights must be finite and must not require autograd")
        if torch.any(weights[self.source < self.n_exc] < 0) or torch.any(
            weights[self.source >= self.n_exc] > 0
        ):
            raise ValueError("weight signs must respect excitatory/inhibitory source identity")


def random_synapses(
    *,
    seed: int,
    n_exc: int = 320,
    n_inh: int = 80,
    fan_in_exc: int = 40,
    fan_in_inh: int = 10,
    ee_weight_mv: float = 0.5,
    ei_weight_mv: float = 2.0,
    inhibitory_weight_mv: float = -4.0,
    dtype: torch.dtype = torch.float64,
) -> Synapses:
    """Uniform fixed fan-in sampling without replacement, using a local CPU RNG.

    Generates O(N+M) storage without dense adjacency; per-target permutations
    take O(N²) total time. Out-degree is intentionally not fixed.
    """
    for name, value in (
        ("n_exc", n_exc),
        ("n_inh", n_inh),
        ("fan_in_exc", fan_in_exc),
        ("fan_in_inh", fan_in_inh),
    ):
        _count(value, name)
    if n_exc + n_inh == 0:
        raise ValueError("at least one neuron is required")
    if fan_in_exc > max(0, n_exc - 1) or fan_in_inh > max(0, n_inh - 1):
        raise ValueError("fan-in exceeds available sources after self-exclusion")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be float32 or float64")
    if not all(math.isfinite(w) for w in (ee_weight_mv, ei_weight_mv, inhibitory_weight_mv)):
        raise ValueError("initial weights must be finite")
    if min(ee_weight_mv, ei_weight_mv) < 0 or inhibitory_weight_mv > 0:
        raise ValueError("initial weights must respect E/I signs")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    e_pool = torch.arange(n_exc, device="cpu")
    i_pool = torch.arange(n_exc, n_exc + n_inh, device="cpu")
    sources = []
    for target_id in range(n_exc + n_inh):
        e_candidates = e_pool[e_pool != target_id]
        i_candidates = i_pool[i_pool != target_id]
        e_selected = e_candidates[
            torch.randperm(len(e_candidates), generator=generator, device="cpu")[:fan_in_exc]
        ]
        i_selected = i_candidates[
            torch.randperm(len(i_candidates), generator=generator, device="cpu")[:fan_in_inh]
        ]
        sources.append(torch.cat((e_selected, i_selected)).sort().values)
    source = torch.cat(sources)
    target = torch.arange(n_exc + n_inh, device="cpu").repeat_interleave(fan_in_exc + fan_in_inh)
    weights = torch.full(source.shape, inhibitory_weight_mv, dtype=dtype, device="cpu")
    weights[(source < n_exc) & (target < n_exc)] = ee_weight_mv
    weights[(source < n_exc) & (target >= n_exc)] = ei_weight_mv
    return Synapses(n_exc, n_inh, source, target, weights)


@dataclass(frozen=True)
class NetworkState:
    """Fast state at t_n. Recreating this state preserves the separate synapses.

    recurrent_drive_mv is the drive used over the previous interval, y^(n-1).
    spike_history rows are s^(n-D), ..., s^n, oldest first (D+1 rows).
    """

    neurons: LIFState
    recurrent_drive_mv: Tensor
    spike_history: Tensor


@dataclass(frozen=True)
class Network:
    """Fixed network configuration with explicit, caller-owned fast state."""

    synapses: Synapses
    neurons: LIFParameters = field(default_factory=LIFParameters)
    tau_syn_ms: float = 5.0
    delay_ms: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.tau_syn_ms) or self.tau_syn_ms <= 0:
            raise ValueError("tau_syn_ms must be finite and positive")
        if not math.isfinite(self.delay_ms) or self.delay_ms <= 0:
            raise ValueError("delay_ms must be finite and positive")
        ratio = self.delay_ms / self.neurons.dt_ms
        if (
            not math.isfinite(ratio)
            or ratio < 1
            or not math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-9)
        ):
            raise ValueError("delay_ms must be a positive integer multiple of dt_ms")

    @property
    def delay_steps(self) -> int:
        return round(self.delay_ms / self.neurons.dt_ms)

    def initial_state(self) -> NetworkState:
        """Reset all fast state to rest/zero; leave graph and weights untouched."""
        n = self.synapses.n_neurons
        dtype = self.synapses.weight_mv.dtype
        return NetworkState(
            initial_state(n, self.neurons, dtype=dtype),
            torch.zeros(n, dtype=dtype, device="cpu"),
            torch.zeros((self.delay_steps + 1, n), dtype=torch.bool, device="cpu"),
        )

    @torch.no_grad()
    def step(
        self, state: NetworkState, external_drive_mv: Tensor, *, weight_mv: Tensor | None = None
    ) -> tuple[NetworkState, Tensor]:
        """Deliver arrivals at t_n, hold drive, then emit endpoint events at t_(n+1).

        Returns fresh state and bool spikes[N]; never mutates input tensors or
        weights. Emitted spikes spend D complete intervals in transit before
        they can influence a membrane integration. No same-step cascades.
        """
        n = self.synapses.n_neurons
        dtype = self.synapses.weight_mv.dtype
        for vector in (state.neurons.voltage_mv, state.recurrent_drive_mv, external_drive_mv):
            if vector.shape != (n,) or vector.dtype != dtype or vector.device.type != "cpu":
                raise ValueError("voltage and drives must be CPU [N] tensors matching weight dtype")
            if vector.requires_grad or not torch.isfinite(vector).all():
                raise ValueError("voltage and drives must be finite and must not require autograd")
        history = state.spike_history
        if (
            history.shape != (self.delay_steps + 1, n)
            or history.dtype != torch.bool
            or history.device.type != "cpu"
        ):
            raise ValueError("spike_history must be a CPU bool tensor with shape [D+1, N]")
        weights = self.synapses.weight_mv if weight_mv is None else weight_mv
        self.synapses.validate_weight_values(weights)
        arrivals = history[0]
        recurrent = state.recurrent_drive_mv * math.exp(-self.neurons.dt_ms / self.tau_syn_ms)
        recurrent.index_add_(0, self.synapses.target, weights * arrivals[self.synapses.source])
        next_neurons, spikes = step(state.neurons, recurrent + external_drive_mv, self.neurons)
        next_history = torch.cat((history[1:], spikes.unsqueeze(0)))
        return NetworkState(next_neurons, recurrent, next_history), spikes

    def delayed_arrivals(self, state: NetworkState) -> Tensor:
        """Read source events delivered at this boundary; does not alter state."""
        history = state.spike_history
        expected = (self.delay_steps + 1, self.synapses.n_neurons)
        if history.shape != expected or history.dtype != torch.bool or history.device.type != "cpu":
            raise ValueError("spike_history must be a CPU bool tensor with shape [D+1, N]")
        return history[0]

    @torch.no_grad()
    def step_with_plasticity(
        self,
        state: NetworkState,
        plasticity: PlasticityState,
        external_drive_mv: Tensor,
        parameters: PlasticityParameters,
        *,
        learning_enabled: bool = True,
    ) -> tuple[NetworkState, PlasticityState, Tensor]:
        """Run M1 propagation with persistent weights, then perform one local update.

        Arrivals use pre-update weights. Updates receive only delayed source
        arrivals and endpoint postsynaptic spikes, never experiment ground truth.
        """
        arrivals = self.delayed_arrivals(state)
        next_state, spikes = self.step(state, external_drive_mv, weight_mv=plasticity.weight_mv)
        next_plasticity = update(
            self.synapses,
            plasticity,
            arrivals,
            spikes,
            parameters,
            dt_ms=self.neurons.dt_ms,
            enabled=learning_enabled,
        )
        return next_state, next_plasticity, spikes
