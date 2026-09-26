"""Shared evaluation helpers for the standalone BCPNN models.

Experiments 011-013 each carried their own copy of the unambiguous-cue and
pattern helpers, and scored exact set match only.  Exact set match is
all-or-nothing and structurally rewards a read-out that emits a fixed
cardinality, so this module also provides precision, recall and F1 for the same
completion, which separate "missing features" from "extra features".

Nothing here is imported by the models; it is evaluation only.
"""

from itertools import combinations

import torch
from torch import Tensor


def arbitrary_patterns(
    count: int, seed: int, *, n_features: int = 16, active: int = 4
) -> Tensor:
    """Return ``count`` random ``active``-of-``n_features`` patterns, sorted."""
    if active > n_features:
        raise ValueError("active cannot exceed n_features")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rows = [
        torch.randperm(n_features, generator=generator)[:active].sort().values
        for _ in range(count)
    ]
    return torch.stack(rows)


def unambiguous_cues(patterns: Tensor) -> list[tuple[int, Tensor]]:
    """All two-feature cues whose pair occurs in exactly one stored pattern."""
    owners: dict[tuple[int, ...], list[int]] = {}
    for pattern_id, pattern in enumerate(patterns):
        for pair in combinations(pattern.tolist(), 2):
            owners.setdefault(pair, []).append(pattern_id)
    return [
        (pattern_id, torch.tensor(list(pair), dtype=torch.int64))
        for pair, ids in owners.items()
        if len(ids) == 1
        for pattern_id in ids
    ]


def completion_metrics(predicted: set[int], expected: set[int]) -> dict[str, float]:
    """Score one completed cue.

    ``predicted`` and ``expected`` are the *withheld* feature sets.  Precision is
    the fraction of predicted features that belong, recall the fraction of
    withheld features that were recovered, and ``exact`` is 1 only when the two
    sets are equal.
    """
    true_positive = len(predicted & expected)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(expected) if expected else 1.0
    denominator = precision + recall
    return {
        "exact": float(predicted == expected),
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / denominator if denominator else 0.0,
    }


def summarise(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric over scored cues."""
    if not rows:
        raise ValueError("nothing to summarise")
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


# A structured, spatially correlated task: ten digit glyphs on a 5x5 pixel grid.
# Unlike random k-of-n patterns, active pixels cluster into strokes, patterns
# overlap heavily, and cues are formed by occlusion rather than feature sampling.
DIGIT_GLYPHS = (
    ("01110", "10001", "10001", "10001", "01110"),  # 0
    ("00100", "01100", "00100", "00100", "01110"),  # 1
    ("01110", "10001", "00110", "01000", "11111"),  # 2
    ("11110", "00001", "01110", "00001", "11110"),  # 3
    ("00010", "00110", "01010", "11111", "00010"),  # 4
    ("11111", "10000", "11110", "00001", "11110"),  # 5
    ("01110", "10000", "11110", "10001", "01110"),  # 6
    ("11111", "00001", "00010", "00100", "00100"),  # 7
    ("01110", "10001", "01110", "10001", "01110"),  # 8
    ("01110", "10001", "01111", "00001", "01110"),  # 9
)
GLYPH_SIDE = 5


def glyph_patterns() -> tuple[Tensor, ...]:
    """Active pixel indices of each digit glyph, row-major on a 5x5 grid."""
    patterns = []
    for glyph in DIGIT_GLYPHS:
        pixels = [
            row * GLYPH_SIDE + column
            for row, line in enumerate(glyph)
            for column, char in enumerate(line)
            if char == "1"
        ]
        patterns.append(torch.tensor(pixels, dtype=torch.int64))
    return tuple(patterns)


def occluded_cues(
    patterns: tuple[Tensor, ...], *, keep: float, seed: int
) -> list[tuple[int, Tensor]]:
    """Cue each glyph by keeping a random ``keep`` fraction of its active pixels."""
    if not 0.0 < keep <= 1.0:
        raise ValueError("keep must be in (0, 1]")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cues = []
    for pattern_id, pattern in enumerate(patterns):
        kept = max(1, int(round(keep * pattern.numel())))
        chosen = pattern[torch.randperm(pattern.numel(), generator=generator)[:kept]]
        cues.append((pattern_id, chosen.sort().values))
    return cues


def nearest_pattern(predicted: set[int], patterns: tuple[Tensor, ...]) -> int:
    """Index of the stored pattern with the largest overlap with ``predicted``."""
    return max(
        range(len(patterns)),
        key=lambda index: len(predicted & set(patterns[index].tolist())),
    )
