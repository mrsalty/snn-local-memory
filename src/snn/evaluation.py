"""External population decoding and metrics for M3; never imported by core dynamics."""

from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from .encoding import FeatureEncoding


@dataclass(frozen=True)
class RecallMetrics:
    recovery: float
    false_positive_rate: float
    precision: float
    f1: float
    exact: bool
    selectivity_hz: float
    active_features: int

    def as_dict(self) -> dict[str, float | bool | int]:
        return asdict(self)


def population_rates(
    spikes: Tensor, encoding: FeatureEncoding, *, start_step: int, end_step: int, dt_ms: float
) -> Tensor:
    """Mean per-cell feature rates in Hz over endpoint events in [start_step, end_step)."""
    if spikes.ndim != 2 or spikes.dtype != torch.bool or spikes.device.type != "cpu":
        raise ValueError("spikes must be a CPU bool tensor with shape [time, neurons]")
    if spikes.shape[1] < encoding.n_exc or not 0 <= start_step < end_step <= spikes.shape[0]:
        raise ValueError("invalid population-rate window")
    if dt_ms <= 0:
        raise ValueError("dt_ms must be positive")
    counts = spikes[start_step:end_step, encoding.populations].sum(dim=(0, 2))
    duration_ms = (end_step - start_step) * dt_ms
    return counts.to(torch.float64) * (1000.0 / (encoding.population_size * duration_ms))


def score_reconstruction(
    rates_hz: Tensor,
    *,
    target_features: Tensor,
    cue_features: Tensor,
    threshold_hz: float = 5.0,
) -> RecallMetrics:
    """Score only withheld target features and absent distractor features."""
    if rates_hz.ndim != 1 or rates_hz.dtype not in (torch.float32, torch.float64):
        raise ValueError("rates_hz must be a floating vector")
    if threshold_hz < 0:
        raise ValueError("threshold_hz must be nonnegative")
    n_features = rates_hz.numel()
    for name, features in (("target_features", target_features), ("cue_features", cue_features)):
        if features.ndim != 1 or features.dtype != torch.int64:
            raise ValueError(f"{name} must be an int64 vector")
        if torch.any((features < 0) | (features >= n_features)):
            raise ValueError(f"{name} outside rate vector")
    if torch.unique(target_features).numel() != target_features.numel():
        raise ValueError("target features must be unique")
    if not torch.all(torch.isin(cue_features, target_features)):
        raise ValueError("cue features must belong to target features")

    predicted = rates_hz >= threshold_hz
    target = torch.zeros(n_features, dtype=torch.bool)
    cue = torch.zeros(n_features, dtype=torch.bool)
    target[target_features] = True
    cue[cue_features] = True
    withheld = target & ~cue
    distractor = ~target
    tp = (predicted & withheld).sum().item()
    fn = (~predicted & withheld).sum().item()
    fp = (predicted & distractor).sum().item()
    recovery = tp / int(withheld.sum())
    fpr = fp / int(distractor.sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    exact = bool(torch.all(predicted[withheld]) and not torch.any(predicted[distractor]))
    selectivity = rates_hz[withheld].mean().item() - rates_hz[distractor].mean().item()
    return RecallMetrics(recovery, fpr, precision, f1, exact, selectivity, int(predicted.sum()))
