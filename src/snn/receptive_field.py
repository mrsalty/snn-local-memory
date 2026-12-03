"""Local competitive patch codes for binary 14×14 inputs.

The encoder learns a small codebook from local input patches with winner-only
prototype updates. It supplies a sparse location-by-code representation without
digit labels or clean reconstruction targets.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ReceptiveFieldParameters:
    side: int = 14
    patch_size: int = 3
    stride: int = 2
    n_codes: int = 8
    presentations: int = 50_000
    learning_rate: float = 0.05


@dataclass(frozen=True)
class ReceptiveFieldMemory:
    prototypes: Tensor
    parameters: ReceptiveFieldParameters


def _patches(activity: Tensor, parameters: ReceptiveFieldParameters) -> Tensor:
    if activity.ndim != 2 or activity.shape[1] != parameters.side**2:
        raise ValueError("activity must be [examples, side²]")
    images = activity.reshape(-1, parameters.side, parameters.side)
    patches = images.unfold(1, parameters.patch_size, parameters.stride).unfold(
        2, parameters.patch_size, parameters.stride
    )
    return patches.reshape(activity.shape[0], -1, parameters.patch_size**2)


def _scores(prototypes: Tensor, patches: Tensor) -> Tensor:
    return patches @ prototypes.T / prototypes.sum(dim=1).clamp_min(1e-6).sqrt()


def fit(
    activity: Tensor,
    *,
    parameters: ReceptiveFieldParameters | None = None,
    seed: int = 0,
) -> ReceptiveFieldMemory:
    """Learn local patch prototypes using only corrupted input activity."""
    parameters = ReceptiveFieldParameters() if parameters is None else parameters
    if parameters.n_codes <= 0 or parameters.presentations <= 0:
        raise ValueError("n_codes and presentations must be positive")
    if not 0.0 < parameters.learning_rate <= 1.0:
        raise ValueError("learning_rate must be in (0, 1]")
    if activity.dtype != torch.float64 or activity.device.type != "cpu":
        raise ValueError("activity must be a CPU float64 tensor")
    if torch.any((activity < 0.0) | (activity > 1.0)):
        raise ValueError("activity entries must lie in [0, 1]")
    patches = _patches(activity, parameters)
    flattened = patches.reshape(-1, parameters.patch_size**2)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randint(flattened.shape[0], (parameters.n_codes,), generator=generator)
    prototypes = flattened[initial].clone()
    for _ in range(parameters.presentations):
        patch = flattened[int(torch.randint(flattened.shape[0], (1,), generator=generator))]
        winner = int(torch.argmax(_scores(prototypes, patch.unsqueeze(0))[0]))
        prototypes[winner] += parameters.learning_rate * (patch - prototypes[winner])
    return ReceptiveFieldMemory(prototypes, parameters)


def encode(memory: ReceptiveFieldMemory, activity: Tensor) -> Tensor:
    """Return one active learned code for every local patch location."""
    patches = _patches(activity, memory.parameters)
    if activity.dtype != torch.float64 or activity.device.type != "cpu":
        raise ValueError("activity must be a CPU float64 tensor")
    scores = _scores(memory.prototypes, patches.reshape(-1, patches.shape[-1]))
    winners = torch.argmax(scores, dim=1).reshape(activity.shape[0], -1)
    n_locations = winners.shape[1]
    encoded = torch.zeros(
        activity.shape[0], n_locations * memory.parameters.n_codes, dtype=torch.float64
    )
    positions = torch.arange(n_locations).unsqueeze(0) * memory.parameters.n_codes
    encoded.scatter_(1, positions + winners, 1.0)
    return encoded
