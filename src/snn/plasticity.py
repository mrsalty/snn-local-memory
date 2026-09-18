"""M2: bounded local learning rules operating only on existing E→E edges.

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

LearningRule = Literal["fixed", "hebbian", "stdp"]


@dataclass(frozen=True)
class PlasticityParameters:
    """Local-rule settings; rates are mV per trace-weighted spike pair."""

    rule: LearningRule = "fixed"
    tau_pre_ms: float = 20.0
    tau_post_ms: float = 20.0
    eta_hebb_mv: float = 0.01
    eta_plus_mv: float = 0.01
    eta_minus_mv: float = 0.0105
    weight_min_mv: float = 0.0
    weight_max_mv: float = 8.0

    def __post_init__(self) -> None:
        if self.rule not in ("fixed", "hebbian", "stdp"):
            raise ValueError("rule must be fixed, hebbian, or stdp")
        values = (
            self.tau_pre_ms,
            self.tau_post_ms,
            self.eta_hebb_mv,
            self.eta_plus_mv,
            self.eta_minus_mv,
            self.weight_min_mv,
            self.weight_max_mv,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("plasticity parameters must be finite")
        if self.tau_pre_ms <= 0 or self.tau_post_ms <= 0:
            raise ValueError("trace time constants must be positive")
        if min(self.eta_hebb_mv, self.eta_plus_mv, self.eta_minus_mv) < 0:
            raise ValueError("learning rates must be nonnegative")
        if self.weight_min_mv < 0 or self.weight_max_mv < self.weight_min_mv:
            raise ValueError("E→E bounds must satisfy 0 <= minimum <= maximum")


@dataclass(frozen=True)
class PlasticityState:
    """Persistent E→E weights and endpoint-local pre/post event traces.

    ``weight_mv`` is ordered as the immutable topology edge list. Traces are
    per-neuron because all M1 edges have the same transmission delay.
    """

    weight_mv: Tensor
    pre_trace: Tensor
    post_trace: Tensor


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
    )


def reset_traces(state: PlasticityState) -> PlasticityState:
    """Preserve learned weights while clearing only within-trial plasticity state."""
    return PlasticityState(
        state.weight_mv.clone(),
        torch.zeros_like(state.pre_trace),
        torch.zeros_like(state.post_trace),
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
    if torch.any(state.pre_trace < 0) or torch.any(state.post_trace < 0):
        raise ValueError("traces must be nonnegative")
    _validate_events(pre_arrivals, n=n, name="pre_arrivals")
    _validate_events(post_spikes, n=n, name="post_spikes")
    if not enabled:
        return state

    pre_decay = state.pre_trace * math.exp(-dt_ms / parameters.tau_pre_ms)
    post_decay = state.post_trace * math.exp(-dt_ms / parameters.tau_post_ms)
    ee_mask = (synapses.source < synapses.n_exc) & (synapses.target < synapses.n_exc)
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

    # Only E→E synapses are plastic; E→I and I-outgoing values stay exact.
    # The fixed baseline is genuinely fixed, including when a caller chooses
    # weights outside the future plastic-rule bounds.
    if parameters.rule != "fixed":
        weights[ee_mask] = weights[ee_mask].clamp(
            parameters.weight_min_mv, parameters.weight_max_mv
        )
    return PlasticityState(
        weights,
        pre_decay + pre_arrivals.to(dtype=dtype),
        post_decay + post_spikes.to(dtype=dtype),
    )
