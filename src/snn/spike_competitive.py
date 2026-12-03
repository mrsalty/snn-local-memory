"""Event-based competitive encoder used by experiment 026.

The model is deliberately small and inspectable.  Input pixels emit Bernoulli
spikes, feature cells integrate their local input current, and an inhibitory
population receives feature spikes and suppresses later feature spikes.  A
feature-to-label synapse is updated only from the feature's emitted spike count
and the teaching signal at its own output unit.  This is an experimental bridge,
not a hardware-energy claim or a solution to deep credit assignment.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import normalize, one_hot


@dataclass(frozen=True)
class EventMetrics:
    input_spikes: int
    feature_spikes: int
    inhibitory_spikes: int
    synaptic_events: int
    steps: int


def _validate(x: Tensor, weights: Tensor, steps: int) -> None:
    if x.ndim != 2 or weights.ndim != 2 or x.shape[1] != weights.shape[1]:
        raise ValueError("x and weights must be two-dimensional with matching input width")
    if steps <= 0 or not torch.isfinite(x).all() or torch.any((x < 0) | (x > 1)):
        raise ValueError("positive steps and finite x entries in [0, 1] required")


@torch.no_grad()
def event_features(
    x: Tensor,
    weights: Tensor,
    *,
    steps: int = 16,
    threshold: float = 1.0,
    inhibition: float = 0.20,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, EventMetrics]:
    """Return feature spike rates and transparent event counts.

    Each input spike contributes through its input→feature synapses.  A feature
    spike activates one inhibitory cell for that time step; the resulting shared
    inhibition is applied on the following update.  Thus winner selection arises
    from state and spikes, with no ``topk`` selection operation.
    """
    _validate(x, weights, steps)
    if threshold <= 0 or inhibition < 0:
        raise ValueError("threshold must be positive and inhibition nonnegative")
    batch, _ = x.shape
    feature_width = len(weights)
    voltage = torch.zeros(batch, feature_width, dtype=x.dtype)
    counts = torch.zeros_like(voltage)
    inhibitory = torch.zeros(batch, 1, dtype=x.dtype)
    input_count = feature_count = inhibitory_count = events = 0
    for _ in range(steps):
        incoming = torch.rand(x.shape, generator=generator, dtype=x.dtype) < x
        # Every active input fan-outs to every feature in this dense reference.
        input_count += int(incoming.sum())
        events += int(incoming.sum()) * feature_width
        voltage.add_(incoming.to(x.dtype) @ weights.T).sub_(inhibition * inhibitory)
        spikes = voltage >= threshold
        voltage.sub_(spikes.to(x.dtype) * threshold)
        counts.add_(spikes)
        inhibitory = spikes.any(dim=1, keepdim=True).to(x.dtype)
        feature_count += int(spikes.sum())
        inhibitory_count += int(inhibitory.sum())
        events += int(spikes.sum()) + int(inhibitory.sum()) * feature_width
    return counts / steps, EventMetrics(
        input_spikes=input_count,
        feature_spikes=feature_count,
        inhibitory_spikes=inhibitory_count,
        synaptic_events=events,
        steps=steps,
    )


@torch.no_grad()
def learn_event_features(
    x: Tensor,
    *,
    width: int = 512,
    epochs: int = 3,
    steps: int = 16,
    threshold: float = 1.0,
    inhibition: float = 0.20,
    seed: int = 0,
) -> Tensor:
    """Learn input→feature weights from each feature's own output spike count."""
    if len(x) < width:
        raise ValueError("at least width examples required")
    generator = torch.Generator().manual_seed(seed)
    weights = normalize(x[torch.randperm(len(x), generator=generator)[:width]].clone(), dim=1)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), generator=generator).split(128):
            batch = x[ids]
            rates, _ = event_features(
                batch, weights, steps=steps, threshold=threshold,
                inhibition=inhibition, generator=generator
            )
            # A spike-weighted local correlation: only active post-synapses move.
            association = rates.T @ batch / len(batch)
            active = rates.sum(dim=0) > 0
            weights[active] += 0.20 * (normalize(association[active], dim=1) - weights[active])
            weights = normalize(weights, dim=1)
    return weights


@torch.no_grad()
def learn_spike_readout(
    rates: Tensor, labels: Tensor, *, epochs: int = 20, seed: int = 0
) -> Tensor:
    """Output-local delta update using presynaptic *feature spike rates*."""
    if len(rates) != len(labels) or labels.dtype != torch.int64:
        raise ValueError("one int64 label per feature-rate row required")
    generator = torch.Generator().manual_seed(seed)
    weights = torch.zeros(rates.shape[1], 10, dtype=rates.dtype)
    targets = one_hot(labels, 10).to(rates.dtype)
    for _ in range(epochs):
        for ids in torch.randperm(len(rates), generator=generator).split(128):
            pre = rates[ids]
            weights += pre.T @ (targets[ids] - pre @ weights) / len(ids)
    return weights
