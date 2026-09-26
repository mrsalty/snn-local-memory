"""M2: bounded local learning rules operating only on existing synapses.

This module receives spikes and delayed arrivals, never patterns, labels, scores,
losses, gradients, or a network object. It does not mutate its inputs.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .network import Synapses

LearningRule = Literal["fixed", "hebbian", "stdp", "covariance", "selective_inhibition"]


@dataclass(frozen=True)
class PlasticityParameters:
    """Local-rule settings; rates are mV per trace-weighted spike pair.

    ``selective_inhibition`` combines three endpoint-local changes.  E→E and
    E→I contacts strengthen for co-active endpoints.  Co-active I→E contacts
    become less negative, so an interneuron learns to spare the E cells that
    recruited it while retaining inhibition onto its competitors.
    """

    rule: LearningRule = "fixed"
    tau_pre_ms: float = 20.0
    tau_post_ms: float = 20.0
    eta_hebb_mv: float = 0.01
    eta_plus_mv: float = 0.01
    eta_minus_mv: float = 0.0105
    eta_covariance_mv: float = 0.01
    eta_ei_mv: float = 0.01
    eta_ie_release_mv: float = 0.01
    tau_rate_ms: float = 100.0
    weight_min_mv: float = 0.0
    weight_max_mv: float = 8.0
    ei_weight_max_mv: float = 16.0
    inhibitory_weight_min_mv: float = -8.0
    inhibitory_weight_max_mv: float = -0.5

    def __post_init__(self) -> None:
        if self.rule not in ("fixed", "hebbian", "stdp", "covariance", "selective_inhibition"):
            raise ValueError(
                "rule must be fixed, hebbian, stdp, covariance, or selective_inhibition"
            )
        values = (
            self.tau_pre_ms,
            self.tau_post_ms,
            self.eta_hebb_mv,
            self.eta_plus_mv,
            self.eta_minus_mv,
            self.eta_covariance_mv,
            self.eta_ei_mv,
            self.eta_ie_release_mv,
            self.tau_rate_ms,
            self.weight_min_mv,
            self.weight_max_mv,
            self.ei_weight_max_mv,
            self.inhibitory_weight_min_mv,
            self.inhibitory_weight_max_mv,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("plasticity parameters must be finite")
        if self.tau_pre_ms <= 0 or self.tau_post_ms <= 0 or self.tau_rate_ms <= 0:
            raise ValueError("trace and rate time constants must be positive")
        if min(
            self.eta_hebb_mv,
            self.eta_plus_mv,
            self.eta_minus_mv,
            self.eta_covariance_mv,
            self.eta_ei_mv,
            self.eta_ie_release_mv,
        ) < 0:
            raise ValueError("learning rates must be nonnegative")
        if self.weight_min_mv < 0 or self.weight_max_mv < self.weight_min_mv:
            raise ValueError("E→E bounds must satisfy 0 <= minimum <= maximum")
        if self.ei_weight_max_mv < self.weight_min_mv:
            raise ValueError("E→I upper bound must be at least the excitatory lower bound")
        if (
            self.inhibitory_weight_min_mv > self.inhibitory_weight_max_mv
            or self.inhibitory_weight_max_mv > 0
        ):
            raise ValueError("inhibitory bounds must satisfy minimum <= maximum <= 0")


@dataclass(frozen=True)
class PlasticityState:
    """Persistent weights plus endpoint-local short and slow activity state.

    ``weight_mv`` is ordered as the immutable topology edge list. Traces are
    per-neuron because all M1 edges have the same transmission delay.
    """

    weight_mv: Tensor
    pre_trace: Tensor
    post_trace: Tensor
    pre_rate: Tensor
    post_rate: Tensor


def _validate_vector(vector: Tensor, *, n: int, dtype: torch.dtype, name: str) -> None:
    if vector.shape != (n,) or vector.dtype != dtype or vector.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU [N] tensor matching weight dtype")
    if vector.requires_grad or not torch.isfinite(vector).all():
        raise ValueError(f"{name} must be finite and must not require autograd")


def _validate_events(events: Tensor, *, n: int, name: str) -> None:
    if events.shape != (n,) or events.dtype != torch.bool or events.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU bool tensor with shape [N]")


def initial_plasticity_state(synapses: "Synapses") -> PlasticityState:
    """Copy initial graph weights and create zero local traces."""
    synapses.validate_weights()
    n = synapses.n_neurons
    return PlasticityState(
        synapses.weight_mv.clone(),
        torch.zeros(n, dtype=synapses.weight_mv.dtype, device="cpu"),
        torch.zeros(n, dtype=synapses.weight_mv.dtype, device="cpu"),
        torch.zeros(n, dtype=synapses.weight_mv.dtype, device="cpu"),
        torch.zeros(n, dtype=synapses.weight_mv.dtype, device="cpu"),
    )


def reset_traces(state: PlasticityState) -> PlasticityState:
    """Clear short traces while preserving weights and slow local rate estimates."""
    return PlasticityState(
        state.weight_mv.clone(),
        torch.zeros_like(state.pre_trace),
        torch.zeros_like(state.post_trace),
        state.pre_rate.clone(),
        state.post_rate.clone(),
    )


@torch.no_grad()
def update(
    synapses: "Synapses",
    state: PlasticityState,
    pre_arrivals: Tensor,
    post_spikes: Tensor,
    parameters: PlasticityParameters,
    *,
    dt_ms: float,
    enabled: bool = True,
) -> PlasticityState:
    """Apply one boundary-local update after M1 propagation and endpoint spikes.

    ``pre_arrivals`` are source events reaching synapses at this boundary;
    ``post_spikes`` are events emitted at the same boundary by the membrane step.
    Decayed traces deliberately exclude current events, so equal-time pairs make
    no update. With ``enabled=False`` all plasticity state is frozen exactly.
    """
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a bool")
    if not math.isfinite(dt_ms) or dt_ms <= 0:
        raise ValueError("dt_ms must be finite and positive")
    synapses.validate_weight_values(state.weight_mv)
    n = synapses.n_neurons
    dtype = state.weight_mv.dtype
    _validate_vector(state.pre_trace, n=n, dtype=dtype, name="pre_trace")
    _validate_vector(state.post_trace, n=n, dtype=dtype, name="post_trace")
    _validate_vector(state.pre_rate, n=n, dtype=dtype, name="pre_rate")
    _validate_vector(state.post_rate, n=n, dtype=dtype, name="post_rate")
    if torch.any(state.pre_trace < 0) or torch.any(state.post_trace < 0):
        raise ValueError("traces must be nonnegative")
    if torch.any((state.pre_rate < 0) | (state.pre_rate > 1)) or torch.any(
        (state.post_rate < 0) | (state.post_rate > 1)
    ):
        raise ValueError("rates must lie in [0, 1]")
    _validate_events(pre_arrivals, n=n, name="pre_arrivals")
    _validate_events(post_spikes, n=n, name="post_spikes")
    if not enabled:
        return state

    pre_decay = state.pre_trace * math.exp(-dt_ms / parameters.tau_pre_ms)
    post_decay = state.post_trace * math.exp(-dt_ms / parameters.tau_post_ms)
    source_exc = synapses.source < synapses.n_exc
    target_exc = synapses.target < synapses.n_exc
    ee_mask = source_exc & target_exc
    ei_mask = source_exc & ~target_exc
    ie_mask = ~source_exc & target_exc
    weights = state.weight_mv.clone()
    if parameters.rule == "hebbian":
        delta = parameters.eta_hebb_mv * (
            post_spikes[synapses.target] * pre_decay[synapses.source]
            + pre_arrivals[synapses.source] * post_decay[synapses.target]
        )
        weights[ee_mask] += delta[ee_mask]
    elif parameters.rule == "stdp":
        delta = (
            parameters.eta_plus_mv * post_spikes[synapses.target] * pre_decay[synapses.source]
            - parameters.eta_minus_mv * pre_arrivals[synapses.source] * post_decay[synapses.target]
        )
        weights[ee_mask] += delta[ee_mask]
    elif parameters.rule == "covariance":
        # A slow endpoint-local rate estimates the expected short trace under
        # that neuron's usual firing. The rule strengthens unexpectedly
        # correlated pre/post activity and weakens activity that is less
        # correlated than each endpoint's own recent baseline. Current events
        # remain excluded from the pair trace, as for the other pair rules.
        expected_pre = state.pre_rate * (parameters.tau_pre_ms / dt_ms)
        expected_post = state.post_rate * (parameters.tau_post_ms / dt_ms)
        delta = parameters.eta_covariance_mv * (
            post_spikes[synapses.target]
            * (pre_decay[synapses.source] - expected_pre[synapses.source])
            + pre_arrivals[synapses.source]
            * (post_decay[synapses.target] - expected_post[synapses.target])
        )
        weights[ee_mask] += delta[ee_mask]
    elif parameters.rule == "selective_inhibition":
        # Every term is evaluated at an existing synapse from only its delayed
        # presynaptic arrivals and postsynaptic spikes/traces.  The symmetric
        # pair term lets an E assembly recruit an interneuron (E→I).  The same
        # co-activity weakens that interneuron's inhibition onto the assembly
        # (I→E becomes less negative), leaving its inhibition of inactive,
        # competing E cells intact.  E→E associations remain available to
        # recruit withheld pattern features during recall.
        coactive_pair = (
            post_spikes[synapses.target] * pre_decay[synapses.source]
            + pre_arrivals[synapses.source] * post_decay[synapses.target]
        )
        weights[ee_mask] += parameters.eta_hebb_mv * coactive_pair[ee_mask]
        weights[ei_mask] += parameters.eta_ei_mv * coactive_pair[ei_mask]
        weights[ie_mask] += parameters.eta_ie_release_mv * coactive_pair[ie_mask]

    # The fixed baseline is genuinely fixed, including when a caller chooses
    # weights outside the future plastic-rule bounds.
    if parameters.rule != "fixed":
        weights[ee_mask] = weights[ee_mask].clamp(
            parameters.weight_min_mv, parameters.weight_max_mv
        )
    if parameters.rule == "selective_inhibition":
        weights[ei_mask] = weights[ei_mask].clamp(
            parameters.weight_min_mv, parameters.ei_weight_max_mv
        )
        weights[ie_mask] = weights[ie_mask].clamp(
            parameters.inhibitory_weight_min_mv, parameters.inhibitory_weight_max_mv
        )
    rate_fraction = -math.expm1(-dt_ms / parameters.tau_rate_ms)
    return PlasticityState(
        weights,
        pre_decay + pre_arrivals.to(dtype=dtype),
        post_decay + post_spikes.to(dtype=dtype),
        state.pre_rate + (pre_arrivals.to(dtype=dtype) - state.pre_rate) * rate_fraction,
        state.post_rate + (post_spikes.to(dtype=dtype) - state.post_rate) * rate_fraction,
    )


def synaptic_scaling_ee(
    synapses: "Synapses",
    weight_mv: Tensor,
    *,
    target_mv: float,
    min_mv: float = 0.0,
    max_mv: float = 8.0,
) -> Tensor:
    """Divisively rescale each excitatory cell's incoming E→E weights to an L1 budget.

    Homeostatic synaptic scaling (Turrigiano and Nelson, 2004) keeps a neuron's
    total drive inside a stable operating range by multiplying all of its
    synapses by one common factor. This fixed-norm form applies that idea only
    to the plastic E→E subgraph: for every postsynaptic excitatory cell it
    divides its incoming E→E weights so their sum equals ``target_mv``, then
    re-clamps to ``[min_mv, max_mv]``. Fixed E→I and I→* weights are returned
    unchanged.

    The update is strictly local: it reads only each postsynaptic cell's own
    incoming plastic weights and never touches labels, ground truth, the
    evaluation or any global signal. Postsynaptic cells whose E→E budget is
    already zero are left unchanged rather than divided by zero.
    """
    if not math.isfinite(target_mv) or target_mv <= 0.0:
        raise ValueError("target_mv must be finite and positive")
    if not math.isfinite(min_mv) or not math.isfinite(max_mv) or min_mv < 0.0 or max_mv < min_mv:
        raise ValueError("homeostatic bounds must satisfy 0 <= min_mv <= max_mv")
    synapses.validate_weight_values(weight_mv)
    n_exc = synapses.n_exc
    ee_mask = (synapses.source < n_exc) & (synapses.target < n_exc)
    weights = weight_mv.clone()
    if not ee_mask.any():
        return weights
    ee_targets = synapses.target[ee_mask]
    totals = torch.zeros(n_exc, dtype=weights.dtype, device="cpu")
    totals.index_add_(0, ee_targets, weights[ee_mask])
    safe = torch.where(totals > 0.0, totals, torch.ones_like(totals))
    weights[ee_mask] = (weights[ee_mask] * (target_mv / safe[ee_targets])).clamp(min_mv, max_mv)
    synapses.validate_weight_values(weights)
    return weights
