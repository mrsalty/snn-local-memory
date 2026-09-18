"""Fixed seeded population codes for the M3 association experiment."""

from dataclasses import dataclass
from itertools import combinations

import torch
from torch import Tensor


@dataclass(frozen=True)
class FeatureEncoding:
    """Disjoint excitatory-cell populations for anonymous feature IDs."""

    populations: Tensor
    n_exc: int

    def __post_init__(self) -> None:
        if self.populations.ndim != 2 or self.populations.numel() == 0:
            raise ValueError("populations must have nonempty shape [features, cells]")
        if self.populations.dtype != torch.int64 or self.populations.device.type != "cpu":
            raise ValueError("populations must be a CPU int64 tensor")
        if torch.any((self.populations < 0) | (self.populations >= self.n_exc)):
            raise ValueError("population index outside the excitatory range")
        flat = self.populations.flatten()
        if torch.unique(flat).numel() != flat.numel():
            raise ValueError("feature populations must be disjoint")

    @property
    def n_features(self) -> int:
        return self.populations.shape[0]

    @property
    def population_size(self) -> int:
        return self.populations.shape[1]

    def cells_for(self, features: Tensor) -> Tensor:
        """Return unique cells for a CPU int64 vector of feature IDs."""
        if features.ndim != 1 or features.dtype != torch.int64 or features.device.type != "cpu":
            raise ValueError("features must be a CPU int64 vector")
        if torch.any((features < 0) | (features >= self.n_features)):
            raise ValueError("feature index outside the encoding")
        if torch.unique(features).numel() != features.numel():
            raise ValueError("features must be unique")
        return self.populations[features].flatten().sort().values


def random_encoding(*, seed: int, n_exc: int = 320, n_features: int = 16) -> FeatureEncoding:
    """Partition every excitatory cell into equal-size, seeded feature populations."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if isinstance(n_exc, bool) or not isinstance(n_exc, int) or n_exc <= 0:
        raise ValueError("n_exc must be a positive integer")
    if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features <= 0:
        raise ValueError("n_features must be a positive integer")
    if n_exc % n_features:
        raise ValueError("n_exc must divide evenly into n_features")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return FeatureEncoding(
        torch.randperm(n_exc, generator=generator).reshape(n_features, -1), n_exc
    )


def grid_patterns() -> Tensor:
    """Return the four row and four column patterns of an anonymous 4×4 grid."""
    grid = torch.arange(16, dtype=torch.int64).reshape(4, 4)
    return torch.cat((grid, grid.T))


def two_feature_cues(patterns: Tensor) -> tuple[tuple[int, Tensor], ...]:
    """All six two-feature cues per four-feature pattern, retaining pattern IDs externally."""
    if patterns.shape != (8, 4) or patterns.dtype != torch.int64 or patterns.device.type != "cpu":
        raise ValueError("patterns must be the CPU int64 8×4 grid-pattern matrix")
    return tuple(
        (pattern_id, pattern[list(indices)].clone())
        for pattern_id, pattern in enumerate(patterns)
        for indices in combinations(range(4), 2)
    )
