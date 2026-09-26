"""M1: deterministic tensor LIF mechanics plus fixed sparse recurrence."""

from .lif import LIFParameters, LIFState, initial_state, step
from .network import Network, NetworkState, Synapses, random_synapses
from .plasticity import (
    PlasticityParameters,
    PlasticityState,
    initial_plasticity_state,
    reset_traces,
    synaptic_scaling_ee,
    update,
)

__all__ = [
    "LIFParameters",
    "LIFState",
    "Network",
    "NetworkState",
    "PlasticityParameters",
    "PlasticityState",
    "Synapses",
    "initial_state",
    "initial_plasticity_state",
    "random_synapses",
    "reset_traces",
    "step",
    "synaptic_scaling_ee",
    "update",
]
