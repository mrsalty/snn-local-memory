"""Cross-seed report and pre-registered decision criteria for experiment 001.

This module consumes per-seed ``result`` summaries produced by
``snn.experiment.SeedResult.summary_dict`` (the ``"result"`` key of each saved
``seed-*-summary.json``) and evaluates the hypotheses in
``docs/experiments/001_associative_memory.md``. It never touches the simulator,
spikes, feature assignments or ground-truth dynamics.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

H1_PRIMARY_ARM = "hebbian"
H1_CONTROL_ARMS = ("no_update", "scrambled", "shuffled_weights", "no_recurrence")
H1_BOOTSTRAP_CONFIDENCE = 0.9875  # Bonferroni family-wise 5% across four intervals
H2_CONTROL_ARM = "recurrence_cut"
INSTABILITY_RATE_HZ = 100.0

DESCRIPTIVE_METRICS = (
    "primary_recovery",
    "primary_fpr",
    "primary_f1",
    "secondary_recovery",
    "secondary_fpr",
    "secondary_f1",
    "mean_exc_rate_hz",
)


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _nonnegative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Interval:
    """Equal-tailed percentile bootstrap bounds for a seed-level mean."""

    lower: float
    upper: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def bootstrap_mean_interval(
    sample: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 1007,
    confidence: float = 0.95,
) -> Interval:
    """Two-sided percentile bootstrap interval for the mean of ``sample``.

    Resamples the seed-level values with replacement ``n_resamples`` times using a
    local generator and returns the equal-tailed bounds for ``confidence``. Paired
    differences are passed as a sample of per-seed differences, so the interval
    covers their mean and preserves the pairing across seeds. Bounds use PyTorch's
    default linear-interpolated quantiles.
    """
    values = torch.tensor(list(sample), dtype=torch.float64)
    if values.numel() == 0:
        raise ValueError("sample must be nonempty")
    if not torch.isfinite(values).all():
        raise ValueError("sample must be finite")
    _positive_int(n_resamples, "n_resamples")
    _nonnegative_int(seed, "seed")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randint(
        0, values.numel(), (n_resamples, values.numel()), generator=generator, dtype=torch.int64
    )
    means = values[indices].mean(dim=1)
    alpha = 1.0 - confidence
    quantiles = torch.tensor([alpha / 2.0, 1.0 - alpha / 2.0], dtype=torch.float64)
    bounds = torch.quantile(means, quantiles)
    return Interval(float(bounds[0]), float(bounds[1]))


def seed_metric(seed_results: Sequence[dict[str, Any]], arm: str, metric: str) -> list[float]:
    """Extract one per-arm summary metric across the ordered seeds."""
    return [float(seed["summaries"][arm][metric]) for seed in seed_results]


def paired_differences(
    seed_results: Sequence[dict[str, Any]], arm: str, control_arm: str, metric: str
) -> list[float]:
    """Per-seed paired difference ``arm - control_arm`` for one metric."""
    primary = seed_metric(seed_results, arm, metric)
    control = seed_metric(seed_results, control_arm, metric)
    if len(primary) != len(control):
        raise ValueError("arm and control must span the same seeds")
    return [a - b for a, b in zip(primary, control, strict=True)]


@dataclass(frozen=True)
class Decision:
    """Pre-registered H1/H2 outcome with every contributing quantity."""

    h1_supported: bool
    h2_supported: bool
    criteria: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "h1_supported": self.h1_supported,
            "h2_supported": self.h2_supported,
            "criteria": self.criteria,
        }


def _value(mapping: dict[str, Any], key: str) -> float:
    value = mapping.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        return float("nan")
    return float(value)


def _is_stable(
    seed_results: Sequence[dict[str, Any]], *, threshold_hz: float = INSTABILITY_RATE_HZ
) -> bool:
    """True when no trained-arm seed shows non-finite state or >50 ms-window E rate."""
    for seed in seed_results:
        arm = seed.get("training", {}).get(H1_PRIMARY_ARM, {})
        if not math.isfinite(_value(arm, "max_exc_window_rate_hz")):
            return False
        if _value(arm, "max_exc_window_rate_hz") > threshold_hz:
            return False
        for record in seed.get("records", ()):
            if record.get("condition") != H1_PRIMARY_ARM:
                continue
            for key in ("mean_exc_rate_hz", "max_exc_window_rate_hz"):
                if not math.isfinite(_value(record, key)):
                    return False
            if _value(record, "max_exc_window_rate_hz") > threshold_hz:
                return False
    return True


def evaluate_decision(
    seed_results: Sequence[dict[str, Any]],
    *,
    n_resamples: int = 10_000,
    bootstrap_seed: int = 1007,
    recovery_cutoff: float = 0.5,
    fpr_cutoff: float = 0.1,
    f1_margin: float = 0.1,
) -> Decision:
    """Evaluate H1 (primary window) and H2 (secondary window) as pre-registered.

    H1 requires, on the primary window and two-feature cues: mean seed-level
    recovery at least ``recovery_cutoff``; mean distractor FPR at most
    ``fpr_cutoff``; mean uncued F1 at least ``f1_margin`` above each of the four
    control arms; a positive 98.75% paired-bootstrap lower bound for each of those
    four differences; and no high-activity instability. H2 uses the same
    recovery/FPR cutoffs in the secondary window plus a positive 95% paired
    bootstrap F1 gain over the recurrence-cut control.
    """
    _positive_int(n_resamples, "n_resamples")
    _nonnegative_int(bootstrap_seed, "bootstrap_seed")
    if not seed_results:
        raise ValueError("at least one seed result is required")

    def mean(values: Sequence[float]) -> float:
        return sum(values) / len(values)

    h1_recovery_mean = mean(seed_metric(seed_results, H1_PRIMARY_ARM, "primary_recovery"))
    h1_fpr_mean = mean(seed_metric(seed_results, H1_PRIMARY_ARM, "primary_fpr"))

    margins: dict[str, float] = {}
    intervals: dict[str, dict[str, float]] = {}
    margin_ok = True
    bootstrap_ok = True
    for control in H1_CONTROL_ARMS:
        differences = paired_differences(seed_results, H1_PRIMARY_ARM, control, "primary_f1")
        margins[control] = mean(differences)
        intervals[control] = bootstrap_mean_interval(
            differences,
            n_resamples=n_resamples,
            seed=bootstrap_seed,
            confidence=H1_BOOTSTRAP_CONFIDENCE,
        ).as_dict()
        if margins[control] < f1_margin:
            margin_ok = False
        if intervals[control]["lower"] <= 0.0:
            bootstrap_ok = False

    stable = _is_stable(seed_results)
    h1_supported = (
        h1_recovery_mean >= recovery_cutoff
        and h1_fpr_mean <= fpr_cutoff
        and margin_ok
        and bootstrap_ok
        and stable
    )
    h1_criteria: dict[str, Any] = {
        "recovery_mean": h1_recovery_mean,
        "recovery_cutoff": recovery_cutoff,
        "fpr_mean": h1_fpr_mean,
        "fpr_cutoff": fpr_cutoff,
        "f1_margins": margins,
        "f1_margin_cutoff": f1_margin,
        "bootstrap": {"confidence": H1_BOOTSTRAP_CONFIDENCE, "intervals": intervals},
        "stable": stable,
    }

    h2_recovery_mean = mean(seed_metric(seed_results, H1_PRIMARY_ARM, "secondary_recovery"))
    h2_fpr_mean = mean(seed_metric(seed_results, H1_PRIMARY_ARM, "secondary_fpr"))
    h2_differences = paired_differences(
        seed_results, H1_PRIMARY_ARM, H2_CONTROL_ARM, "secondary_f1"
    )
    h2_margin = mean(h2_differences)
    h2_interval = bootstrap_mean_interval(
        h2_differences, n_resamples=n_resamples, seed=bootstrap_seed, confidence=0.95
    ).as_dict()
    h2_supported = (
        h2_recovery_mean >= recovery_cutoff
        and h2_fpr_mean <= fpr_cutoff
        and h2_margin >= f1_margin
        and h2_interval["lower"] > 0.0
    )
    h2_criteria: dict[str, Any] = {
        "recovery_mean": h2_recovery_mean,
        "recovery_cutoff": recovery_cutoff,
        "fpr_mean": h2_fpr_mean,
        "fpr_cutoff": fpr_cutoff,
        "f1_gain_vs_recurrence_cut": h2_margin,
        "f1_margin_cutoff": f1_margin,
        "bootstrap": {"confidence": 0.95, "interval": h2_interval},
    }

    return Decision(h1_supported, h2_supported, {"h1": h1_criteria, "h2": h2_criteria})


def descriptive_intervals(
    seed_results: Sequence[dict[str, Any]],
    *,
    arm: str = H1_PRIMARY_ARM,
    n_resamples: int = 10_000,
    bootstrap_seed: int = 1007,
) -> dict[str, dict[str, float]]:
    """Ordinary 95% seed-bootstrap intervals for descriptive primary-arm metrics."""
    return {
        metric: bootstrap_mean_interval(
            seed_metric(seed_results, arm, metric),
            n_resamples=n_resamples,
            seed=bootstrap_seed,
            confidence=0.95,
        ).as_dict()
        for metric in DESCRIPTIVE_METRICS
    }


def load_seed_results(directory: Path) -> list[dict[str, Any]]:
    """Read ``seed-*-summary.json`` files in seed order and return their ``result`` dicts."""
    paths = sorted(directory.glob("seed-*-summary.json"))
    if not paths:
        raise FileNotFoundError(f"no seed-*-summary.json files under {directory}")
    return [json.loads(path.read_text())["result"] for path in paths]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate experiment 001 decision criteria across saved seed summaries."
    )
    parser.add_argument("directory", type=Path, help="directory of seed-*-summary.json files")
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=1007)
    args = parser.parse_args()
    results = load_seed_results(args.directory)
    report = {
        "n_seeds": len(results),
        "descriptive_95": descriptive_intervals(
            results, n_resamples=args.n_resamples, bootstrap_seed=args.bootstrap_seed
        ),
        "decision": evaluate_decision(
            results, n_resamples=args.n_resamples, bootstrap_seed=args.bootstrap_seed
        ).as_dict(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
