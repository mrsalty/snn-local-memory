"""Small rate-BCPNN associative-memory baseline for the fixed grid patterns.

This is deliberately not a reproduction of the CUDA/MPI spiking BCPNNSim
system.  It isolates the published BCPNN probability-ratio association rule on
the project's existing binary feature task.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class BCPNNMemory:
    """Local marginal/joint probabilities and their derived effective weights."""

    marginal: Tensor
    joint: Tensor
    weight: Tensor
    bias: Tensor


def fit(patterns: Tensor, *, n_features: int = 16, epsilon: float = 1e-6) -> BCPNNMemory:
    """Learn binary feature co-occurrence probabilities from full patterns."""
    if patterns.ndim != 2 or patterns.dtype != torch.int64 or patterns.device.type != "cpu":
        raise ValueError("patterns must be a CPU int64 [patterns, features] tensor")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    x = torch.zeros((patterns.shape[0], n_features), dtype=torch.float64)
    x.scatter_(1, patterns, 1.0)
    marginal = x.mean(dim=0).clamp_min(epsilon)
    joint = (x.T @ x / x.shape[0]).clamp_min(epsilon)
    weight = torch.log(joint / torch.outer(marginal, marginal))
    weight.fill_diagonal_(0.0)
    # Bernoulli prior odds make a feature need more evidence than its base rate.
    bias = torch.log(marginal / (1.0 - marginal))
    return BCPNNMemory(marginal, joint, weight, bias)


def recall(memory: BCPNNMemory, cue: Tensor, *, steps: int = 12) -> Tensor:
    """Clamp cue features and iteratively infer the remaining feature probabilities."""
    if cue.ndim != 1 or cue.dtype != torch.int64 or cue.device.type != "cpu":
        raise ValueError("cue must be a CPU int64 vector")
    activity = memory.marginal.clone()
    activity[cue] = 1.0
    clamped = torch.zeros_like(activity, dtype=torch.bool)
    clamped[cue] = True
    for _ in range(steps):
        proposed = torch.sigmoid(memory.bias + memory.weight @ activity)
        activity = torch.where(clamped, torch.ones_like(activity), proposed)
    return activity
