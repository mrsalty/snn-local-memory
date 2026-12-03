"""Competitive rate features and a postsynaptic-error local label readout.

This is a rate-model bridge, not a claim of spike-driven learning. Competition
and vector normalization require population signals. Labels affect only the
readout; no derivatives or errors are propagated through the feature encoder.
"""

import torch
from torch import Tensor
from torch.nn.functional import normalize, one_hot


@torch.no_grad()
def learn_features(x: Tensor, *, width: int = 512, epochs: int = 3, seed: int = 0) -> Tensor:
    """Spherical winner-only Hebbian centroids; mini-batches average local updates."""
    if x.ndim != 2 or not torch.isfinite(x).all() or len(x) < width:
        raise ValueError("finite examples-by-features input with at least width examples required")
    generator = torch.Generator().manual_seed(seed)
    x = normalize(x, dim=1)
    weights = x[torch.randperm(len(x), generator=generator)[:width]].clone()
    for _ in range(epochs):
        for ids in torch.randperm(len(x), generator=generator).split(256):
            batch = x[ids]
            winners = (batch @ weights.T).argmax(1)
            totals = torch.zeros_like(weights).index_add_(0, winners, batch)
            counts = torch.bincount(winners, minlength=width).to(x.dtype)
            active = counts > 0
            weights[active] += 0.2 * (totals[active] / counts[active, None] - weights[active])
            weights = normalize(weights, dim=1)
    return weights


@torch.no_grad()
def features(x: Tensor, weights: Tensor, *, winners: int = 16) -> Tensor:
    """Sparse graded evidence; inhibition subtracts the next competitor's score."""
    if not 1 <= winners < len(weights):
        raise ValueError("winners must be positive and smaller than feature population")
    scores = normalize(x, dim=1) @ weights.T
    values, indices = scores.topk(winners + 1, dim=1)
    activity = torch.zeros_like(scores)
    evidence = (values[:, :winners] - values[:, -1:]).clamp_min(0)
    # Equal positive competitors still carry evidence; don't turn ties into silence.
    ties = evidence.sum(1) == 0
    evidence[ties] = values[ties, :winners].clamp_min(0)
    activity.scatter_(1, indices[:, :winners], evidence)
    return normalize(activity, dim=1)


@torch.no_grad()
def learn_readout(h: Tensor, labels: Tensor, *, epochs: int = 20, seed: int = 0) -> Tensor:
    """Delta rule: dV[c,j] = eta * (teacher[c] - output[c]) * pre[j].

    An output-local squared-error gradient, not gradient-free learning. Its teacher
    signal is supervised. No encoder feedback, autograd, or hidden derivatives.
    """
    if len(h) != len(labels) or labels.dtype != torch.int64:
        raise ValueError("one int64 label per example required")
    generator = torch.Generator().manual_seed(seed)
    weights = torch.zeros(h.shape[1], 10, dtype=h.dtype)
    targets = one_hot(labels, 10).to(h.dtype)
    for _ in range(epochs):
        for ids in torch.randperm(len(h), generator=generator).split(128):
            pre = h[ids]
            weights += 1.0 * pre.T @ (targets[ids] - pre @ weights) / len(ids)
    return weights


@torch.no_grad()
def spike_rates(activity: Tensor, *, steps: int = 32) -> Tensor:
    """Nonleaky integrate-and-fire rate bridge with subtractive reset.

    Static analog feature currents feed IF neurons; this is spike inference only,
    not a spike-trained encoder or an event-driven implementation.
    """
    if steps <= 0 or torch.any((activity < 0) | (activity > 1)):
        raise ValueError("positive steps and currents in [0,1] required")
    voltage = torch.zeros_like(activity)
    counts = torch.zeros_like(activity)
    for _ in range(steps):
        voltage += activity
        spikes = voltage >= 1.0
        voltage -= spikes.to(activity.dtype)
        counts += spikes
    return counts / steps


@torch.no_grad()
def spike_features(
    x: Tensor,
    weights: Tensor,
    *,
    winners: int = 16,
    steps: int = 16,
    trace_decay: float = 0.8,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sparse features from Bernoulli input spikes and decaying presynaptic traces.

    A pixel's value is its probability of an input spike at each time step.  The
    trace is local to each presynaptic feature; its dot product with a centroid
    drives feature competition.  The routine returns time-averaged competitive
    feature activity, suitable for a downstream local label rule.
    """
    if not 1 <= winners < len(weights) or steps <= 0 or not 0.0 <= trace_decay < 1.0:
        raise ValueError("valid winners, positive steps, and trace_decay in [0, 1) required")
    if x.ndim != 2 or x.shape[1] != weights.shape[1] or torch.any((x < 0) | (x > 1)):
        raise ValueError("x must be [examples, features] with entries in [0, 1]")
    trace = torch.zeros_like(x)
    summed = torch.zeros(x.shape[0], weights.shape[0], dtype=x.dtype)
    for _ in range(steps):
        spikes = torch.rand(x.shape, generator=generator, dtype=x.dtype) < x
        trace.mul_(trace_decay).add_(spikes.to(x.dtype))
        summed += features(trace, weights, winners=winners)
    return summed / steps


@torch.no_grad()
def learn_spike_features(
    x: Tensor,
    *,
    width: int = 512,
    epochs: int = 3,
    steps: int = 16,
    trace_decay: float = 0.8,
    seed: int = 0,
) -> Tensor:
    """Learn centroids from spike traces with a winner-only local update.

    This is deliberately a single competitive layer: no hidden error, weight
    transport, or autograd reaches these synapses. Batch aggregation only makes
    simultaneous independent local updates deterministic and inexpensive.
    """
    if x.ndim != 2 or not torch.isfinite(x).all() or len(x) < width:
        raise ValueError("finite examples-by-features input with at least width examples required")
    if steps <= 0 or not 0.0 <= trace_decay < 1.0 or torch.any((x < 0) | (x > 1)):
        raise ValueError("valid spike parameters and inputs in [0, 1] required")
    generator = torch.Generator().manual_seed(seed)
    weights = normalize(x[torch.randperm(len(x), generator=generator)[:width]].clone(), dim=1)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), generator=generator).split(256):
            batch = x[ids]
            trace = torch.zeros_like(batch)
            evidence = torch.zeros_like(batch)
            for _ in range(steps):
                spikes = torch.rand(batch.shape, generator=generator, dtype=batch.dtype) < batch
                trace.mul_(trace_decay).add_(spikes.to(batch.dtype))
                evidence += trace
            evidence /= steps
            winners = (normalize(evidence, dim=1) @ weights.T).argmax(1)
            totals = torch.zeros_like(weights).index_add_(0, winners, normalize(evidence, dim=1))
            counts = torch.bincount(winners, minlength=width).to(x.dtype)
            active = counts > 0
            weights[active] += 0.2 * (totals[active] / counts[active, None] - weights[active])
            weights = normalize(weights, dim=1)
    return weights
