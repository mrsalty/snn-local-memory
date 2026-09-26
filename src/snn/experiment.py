"""M3 controlled partial-cue experiment; evaluation stays outside neural dynamics."""

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass, replace
from itertools import chain
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from .encoding import FeatureEncoding, grid_patterns, random_encoding, two_feature_cues
from .evaluation import RecallMetrics, population_rates, score_reconstruction
from .lif import LIFParameters
from .network import Network, random_synapses
from .plasticity import (
    PlasticityParameters,
    PlasticityState,
    initial_plasticity_state,
    reset_traces,
    synaptic_scaling_ee,
)

RetrievalMode = Literal["normal", "no_recurrence", "recurrence_cut"]


def _progress(message: str) -> None:
    """Emit a live progress line on stderr without disturbing stdout JSON output."""
    print(message, file=sys.stderr, flush=True)


@dataclass(frozen=True)
class ExperimentConfig:
    """Versioned fixed settings from docs/experiments/001_associative_memory.md."""

    n_exc: int = 320
    n_inh: int = 80
    fan_in_exc: int = 40
    fan_in_inh: int = 10
    n_features: int = 16
    feature_population_size: int = 20
    train_epochs: int = 20
    train_drive_ms: int = 200
    train_blank_ms: int = 100
    cue_ms: int = 100
    retrieval_ms: int = 300
    retrieval_trials: int = 5
    dt_ms: float = 1.0
    input_rate_hz: float = 100.0
    input_event_area_mv_ms: float = 250.0
    rate_threshold_hz: float = 5.0
    ei_weight_mv: float = 2.0
    ei_weight_max_mv: float = 16.0
    inhibitory_weight_mv: float = -4.0
    eta_hebb_mv: float = 0.01
    eta_plus_mv: float = 0.01
    eta_minus_mv: float = 0.0105
    eta_covariance_mv: float = 0.01
    eta_ei_mv: float = 0.01
    eta_ie_release_mv: float = 0.01
    covariance_rate_tau_ms: float = 100.0
    trace_tau_ms: float = 20.0
    weight_min_mv: float = 0.0
    weight_max_mv: float = 8.0
    homeostatic_scaling: bool = False
    covariance_learning: bool = False
    selective_inhibition_learning: bool = False
    ee_l1_target_mv: float = 20.0
    scramble_proposals: int = 10_000

    def __post_init__(self) -> None:
        positive_ints = (
            self.n_exc,
            self.n_inh,
            self.fan_in_exc,
            self.fan_in_inh,
            self.n_features,
            self.feature_population_size,
            self.train_epochs,
            self.train_drive_ms,
            self.train_blank_ms,
            self.cue_ms,
            self.retrieval_ms,
            self.retrieval_trials,
            self.scramble_proposals,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in positive_ints
        ):
            raise ValueError("integer experiment settings must be positive")
        if self.n_exc != self.n_features * self.feature_population_size:
            raise ValueError("n_exc must equal n_features times feature_population_size")
        for duration in (self.train_drive_ms, self.train_blank_ms, self.cue_ms, self.retrieval_ms):
            steps = duration / self.dt_ms
            if not math.isfinite(steps) or not math.isclose(
                steps, round(steps), rel_tol=0, abs_tol=1e-9
            ):
                raise ValueError("durations must be integer multiples of dt_ms")
        if self.cue_ms >= self.retrieval_ms:
            raise ValueError("retrieval_ms must exceed cue_ms")
        if self.input_rate_hz < 0 or self.input_event_area_mv_ms < 0 or self.rate_threshold_hz < 0:
            raise ValueError("input and threshold settings must be nonnegative")
        if not math.isfinite(self.ei_weight_mv) or self.ei_weight_mv < 0:
            raise ValueError("ei_weight_mv must be finite and nonnegative")
        if not math.isfinite(self.ei_weight_max_mv) or self.ei_weight_max_mv < self.ei_weight_mv:
            raise ValueError("ei_weight_max_mv must be finite and at least ei_weight_mv")
        if not math.isfinite(self.inhibitory_weight_mv) or self.inhibitory_weight_mv > 0:
            raise ValueError("inhibitory_weight_mv must be finite and nonpositive")
        if self.homeostatic_scaling:
            if not math.isfinite(self.ee_l1_target_mv) or self.ee_l1_target_mv <= 0:
                raise ValueError("ee_l1_target_mv must be finite and positive")
            if self.ee_l1_target_mv > self.fan_in_exc * self.weight_max_mv:
                raise ValueError("ee_l1_target_mv exceeds the achievable E->E L1 budget per cell")
        if self.covariance_learning:
            if not math.isfinite(self.eta_covariance_mv) or self.eta_covariance_mv < 0:
                raise ValueError("eta_covariance_mv must be finite and nonnegative")
            if not math.isfinite(self.covariance_rate_tau_ms) or self.covariance_rate_tau_ms <= 0:
                raise ValueError("covariance_rate_tau_ms must be finite and positive")
        if self.selective_inhibition_learning:
            if not math.isfinite(self.eta_ei_mv) or self.eta_ei_mv < 0:
                raise ValueError("eta_ei_mv must be finite and nonnegative")
            if not math.isfinite(self.eta_ie_release_mv) or self.eta_ie_release_mv < 0:
                raise ValueError("eta_ie_release_mv must be finite and nonnegative")
        if self.homeostatic_scaling and self.covariance_learning:
            raise ValueError("homeostatic and covariance experiments are separate mechanisms")

    @property
    def train_steps(self) -> int:
        return round((self.train_drive_ms + self.train_blank_ms) / self.dt_ms)

    @property
    def train_drive_steps(self) -> int:
        return round(self.train_drive_ms / self.dt_ms)

    @property
    def cue_steps(self) -> int:
        return round(self.cue_ms / self.dt_ms)

    @property
    def retrieval_steps(self) -> int:
        return round(self.retrieval_ms / self.dt_ms)

    @property
    def primary_window(self) -> tuple[int, int]:
        return round(50 / self.dt_ms), self.cue_steps

    @property
    def secondary_window(self) -> tuple[int, int]:
        return round(200 / self.dt_ms), self.retrieval_steps

    def plasticity(
        self, rule: Literal["fixed", "hebbian", "stdp", "covariance", "selective_inhibition"]
    ) -> PlasticityParameters:
        return PlasticityParameters(
            rule=rule,
            tau_pre_ms=self.trace_tau_ms,
            tau_post_ms=self.trace_tau_ms,
            eta_hebb_mv=self.eta_hebb_mv,
            eta_plus_mv=self.eta_plus_mv,
            eta_minus_mv=self.eta_minus_mv,
            eta_covariance_mv=self.eta_covariance_mv,
            eta_ei_mv=self.eta_ei_mv,
            eta_ie_release_mv=self.eta_ie_release_mv,
            tau_rate_ms=self.covariance_rate_tau_ms,
            weight_min_mv=self.weight_min_mv,
            weight_max_mv=self.weight_max_mv,
            ei_weight_max_mv=self.ei_weight_max_mv,
        )


@dataclass(frozen=True)
class TrainingSchedule:
    """Externally generated presentation feature sets and paired stimulus seeds."""

    features: tuple[Tensor, ...]
    stimulus_seeds: tuple[int, ...]


@dataclass(frozen=True)
class TrainingResult:
    plasticity: PlasticityState
    mean_exc_rate_hz: float
    mean_inh_rate_hz: float
    max_exc_rate_hz: float
    max_exc_window_rate_hz: float
    ee_weight_at_upper_fraction: float
    mean_ei_weight_mv: float
    mean_ie_weight_mv: float


@dataclass(frozen=True)
class TrialRecord:
    condition: str
    pattern_id: int
    cue_features: tuple[int, ...]
    primary: RecallMetrics
    secondary: RecallMetrics
    mean_exc_rate_hz: float
    mean_inh_rate_hz: float
    max_exc_window_rate_hz: float

    def as_dict(self) -> dict[str, object]:
        return {
            "condition": self.condition,
            "pattern_id": self.pattern_id,
            "cue_features": list(self.cue_features),
            "primary": self.primary.as_dict(),
            "secondary": self.secondary.as_dict(),
            "mean_exc_rate_hz": self.mean_exc_rate_hz,
            "mean_inh_rate_hz": self.mean_inh_rate_hz,
            "max_exc_window_rate_hz": self.max_exc_window_rate_hz,
        }


@dataclass(frozen=True)
class SeedResult:
    root_seed: int
    summaries: dict[str, dict[str, float]]
    records: tuple[TrialRecord, ...]
    training: dict[str, TrainingResult]
    representative_spikes: Tensor
    empty_cue_summary: dict[str, float]
    encoding: FeatureEncoding
    topology_source: Tensor
    topology_target: Tensor
    final_hebbian_weights: Tensor

    def summary_dict(self) -> dict[str, object]:
        training_summaries = {
            name: {
                "mean_exc_rate_hz": result.mean_exc_rate_hz,
                "mean_inh_rate_hz": result.mean_inh_rate_hz,
                "max_exc_rate_hz": result.max_exc_rate_hz,
                "max_exc_window_rate_hz": result.max_exc_window_rate_hz,
                "ee_weight_at_upper_fraction": result.ee_weight_at_upper_fraction,
                "mean_ei_weight_mv": result.mean_ei_weight_mv,
                "mean_ie_weight_mv": result.mean_ie_weight_mv,
            }
            for name, result in self.training.items()
        }
        return {
            "root_seed": self.root_seed,
            "summaries": self.summaries,
            "training": training_summaries,
            "empty_cue": self.empty_cue_summary,
            "records": [record.as_dict() for record in self.records],
        }


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _seed_stream(seed: int, count: int) -> tuple[int, ...]:
    values = torch.randint(0, 2**63 - 1, (count,), generator=_generator(seed), dtype=torch.int64)
    return tuple(int(value) for value in values.tolist())


def _incidence_to_patterns(incidence: Tensor) -> Tensor:
    if incidence.shape != (8, 16) or incidence.dtype != torch.bool:
        raise ValueError("incidence must be an 8×16 boolean matrix")
    if not torch.all(incidence.sum(dim=1) == 4):
        raise ValueError("each training pattern must have four features")
    return torch.stack(tuple(torch.nonzero(row).flatten() for row in incidence))


def _scramble_incidence(patterns: Tensor, generator: torch.Generator, proposals: int) -> Tensor:
    """Checkerboard swaps preserve each row/column marginal exactly."""
    incidence = torch.zeros((8, 16), dtype=torch.bool)
    incidence.scatter_(1, patterns, True)
    for _ in range(proposals):
        rows = torch.randperm(8, generator=generator)[:2]
        columns = torch.randperm(16, generator=generator)[:2]
        r0, r1 = int(rows[0]), int(rows[1])
        c0, c1 = int(columns[0]), int(columns[1])
        diagonal = incidence[r0, c0] == incidence[r1, c1]
        off_diagonal = incidence[r0, c1] == incidence[r1, c0]
        if diagonal and off_diagonal and incidence[r0, c0] != incidence[r0, c1]:
            incidence[r0, c0] = ~incidence[r0, c0]
            incidence[r1, c1] = ~incidence[r1, c1]
            incidence[r0, c1] = ~incidence[r0, c1]
            incidence[r1, c0] = ~incidence[r1, c0]
    return incidence


def make_training_schedule(
    config: ExperimentConfig, *, root_seed: int, scrambled: bool
) -> TrainingSchedule:
    """Make presentation order and inputs before training any arm."""
    patterns = grid_patterns()
    order_generator = _generator(10 * root_seed + 2)
    scramble_generator = _generator(10 * root_seed + 5)
    features = []
    for _ in range(config.train_epochs):
        epoch_patterns = (
            _incidence_to_patterns(
                _scramble_incidence(patterns, scramble_generator, config.scramble_proposals)
            )
            if scrambled
            else patterns
        )
        for row in torch.randperm(8, generator=order_generator).tolist():
            features.append(epoch_patterns[row].clone())
    return TrainingSchedule(tuple(features), _seed_stream(10 * root_seed + 3, len(features)))


def poisson_drive(
    network: Network,
    encoding: FeatureEncoding,
    features: Tensor,
    *,
    input_steps: int,
    total_steps: int,
    seed: int,
    config: ExperimentConfig,
) -> Tensor:
    """Generate numeric input only; it neither observes nor controls output spikes."""
    if not 0 < input_steps <= total_steps:
        raise ValueError("input_steps must be in [1, total_steps]")
    cells = encoding.cells_for(features)
    n = network.synapses.n_neurons
    dtype = network.synapses.weight_mv.dtype
    drive = torch.zeros((total_steps, n), dtype=dtype)
    expected_count = config.input_rate_hz * config.dt_ms / 1000.0
    if cells.numel():
        count = torch.poisson(
            torch.full((input_steps, cells.numel()), expected_count, dtype=dtype),
            generator=_generator(seed),
        )
        drive[:input_steps, cells] = count * (config.input_event_area_mv_ms / config.dt_ms)
    return drive


def train(
    network: Network,
    encoding: FeatureEncoding,
    schedule: TrainingSchedule,
    parameters: PlasticityParameters,
    config: ExperimentConfig,
    *,
    homeostatic: bool = False,
) -> TrainingResult:
    """Train with full externally supplied patterns, retaining only synaptic weights."""
    plasticity = initial_plasticity_state(network.synapses)
    exc_rates, inh_rates, exc_windows = [], [], []
    presentations_per_epoch = len(schedule.features) // config.train_epochs
    for presentation, (features, seed) in enumerate(
        zip(schedule.features, schedule.stimulus_seeds, strict=True)
    ):
        if presentations_per_epoch and presentation % presentations_per_epoch == 0:
            _progress(
                f"    epoch {presentation // presentations_per_epoch + 1}/{config.train_epochs}"
            )
        neural = network.initial_state()
        plasticity = reset_traces(plasticity)
        drive = poisson_drive(
            network,
            encoding,
            features,
            input_steps=config.train_drive_steps,
            total_steps=config.train_steps,
            seed=seed,
            config=config,
        )
        spikes = torch.empty((config.train_steps, network.synapses.n_neurons), dtype=torch.bool)
        for tick, current in enumerate(drive):
            neural, plasticity, spikes[tick] = network.step_with_plasticity(
                neural, plasticity, current, parameters
            )
        duration_s = config.train_steps * config.dt_ms / 1000.0
        exc_rates.append(
            spikes[:, : network.synapses.n_exc].sum().item() / (network.synapses.n_exc * duration_s)
        )
        inh_rates.append(
            spikes[:, network.synapses.n_exc :].sum().item() / (network.synapses.n_inh * duration_s)
        )
        exc_windows.append(_max_window_exc_rate_hz(spikes, network.synapses.n_exc, config.dt_ms))
        if homeostatic:
            plasticity = replace(
                plasticity,
                weight_mv=synaptic_scaling_ee(
                    network.synapses,
                    plasticity.weight_mv,
                    target_mv=config.ee_l1_target_mv,
                    min_mv=config.weight_min_mv,
                    max_mv=config.weight_max_mv,
                ),
            )
    ee_mask = (network.synapses.source < network.synapses.n_exc) & (
        network.synapses.target < network.synapses.n_exc
    )
    ei_mask = (network.synapses.source < network.synapses.n_exc) & (
        network.synapses.target >= network.synapses.n_exc
    )
    ie_mask = (network.synapses.source >= network.synapses.n_exc) & (
        network.synapses.target < network.synapses.n_exc
    )
    ee_weights = plasticity.weight_mv[ee_mask]
    at_upper = (
        torch.isclose(ee_weights, torch.tensor(config.weight_max_mv, dtype=ee_weights.dtype))
        .float()
        .mean()
    )
    return TrainingResult(
        plasticity,
        float(sum(exc_rates) / len(exc_rates)),
        float(sum(inh_rates) / len(inh_rates)),
        float(max(exc_rates)),
        float(max(exc_windows)),
        float(at_upper),
        float(plasticity.weight_mv[ei_mask].mean()),
        float(plasticity.weight_mv[ie_mask].mean()),
    )


def shuffled_ee_weights(network: Network, state: PlasticityState, *, seed: int) -> PlasticityState:
    """Permute learned E→E weights within each E target, preserving each target multiset."""
    weights = state.weight_mv.clone()
    generator = _generator(seed)
    for target in range(network.synapses.n_exc):
        positions = torch.nonzero(
            (network.synapses.target == target) & (network.synapses.source < network.synapses.n_exc)
        ).flatten()
        if positions.numel() > 1:
            weights[positions] = weights[positions][
                torch.randperm(positions.numel(), generator=generator)
            ]
    return replace(state, weight_mv=weights)


def shuffled_selective_inhibition_weights(
    network: Network, state: PlasticityState, *, seed: int
) -> PlasticityState:
    """Destroy learned placement while retaining each target's class-specific weights.

    E→E, E→I, and I→E contacts were all plastic in this arm.  We therefore
    shuffle each plastic source class separately within every target.  This
    preserves the target's number and multiset of learned excitatory or
    inhibitory weights, while removing which presynaptic cells recruited or
    were spared by that target.
    """
    weights = state.weight_mv.clone()
    generator = _generator(seed)
    for target in range(network.synapses.n_neurons):
        for source_is_exc in (True, False):
            positions = torch.nonzero(
                (network.synapses.target == target)
                & ((network.synapses.source < network.synapses.n_exc) == source_is_exc)
            ).flatten()
            target_is_exc = target < network.synapses.n_exc
            plastic_class = source_is_exc or target_is_exc
            if plastic_class and positions.numel() > 1:
                weights[positions] = weights[positions][
                    torch.randperm(positions.numel(), generator=generator)
                ]
    return replace(state, weight_mv=weights)


def _run_retrieval(
    network: Network,
    encoding: FeatureEncoding,
    weights: PlasticityState,
    cue: Tensor,
    *,
    seed: int,
    mode: RetrievalMode,
    config: ExperimentConfig,
) -> Tensor:
    neural = network.initial_state()
    plasticity = reset_traces(weights)
    drive = poisson_drive(
        network,
        encoding,
        cue,
        input_steps=config.cue_steps,
        total_steps=config.retrieval_steps,
        seed=seed,
        config=config,
    )
    zero_weights = replace(plasticity, weight_mv=torch.zeros_like(plasticity.weight_mv))
    spikes = torch.empty((config.retrieval_steps, network.synapses.n_neurons), dtype=torch.bool)
    for tick, current in enumerate(drive):
        active = (
            zero_weights
            if mode == "no_recurrence" or (mode == "recurrence_cut" and tick >= config.cue_steps)
            else plasticity
        )
        # Retrieval freezes plasticity rather than merely setting a zero update.
        # Some controls override the propagation weights without replacing the
        # retained learned state used for the post-trial integrity check.
        neural, spikes[tick] = network.step(neural, current, weight_mv=active.weight_mv)
    if not torch.equal(plasticity.weight_mv, weights.weight_mv):
        raise RuntimeError("retrieval changed learned weights")
    return spikes


def _max_window_exc_rate_hz(
    spikes: Tensor, n_exc: int, dt_ms: float, *, window_ms: float = 50.0
) -> float:
    """Largest mean E rate over any full, nonoverlapping ``window_ms`` window."""
    window_steps = round(window_ms / dt_ms)
    if window_steps < 1:
        raise ValueError("window_ms must span at least one step")
    exc = spikes[:, :n_exc]
    complete = exc.shape[0] // window_steps * window_steps
    if complete == 0:
        return 0.0
    windows = exc[:complete].reshape(-1, window_steps, n_exc)
    duration_s = window_steps * dt_ms / 1000.0
    rates = windows.sum(dim=(1, 2)).to(torch.float64) / (n_exc * duration_s)
    return float(rates.max())


def _mean_rates(spikes: Tensor, n_exc: int, dt_ms: float) -> tuple[float, float]:
    seconds = spikes.shape[0] * dt_ms / 1000.0
    return (
        spikes[:, :n_exc].sum().item() / (n_exc * seconds),
        spikes[:, n_exc:].sum().item() / ((spikes.shape[1] - n_exc) * seconds),
    )


def evaluate_condition(
    network: Network,
    encoding: FeatureEncoding,
    patterns: Tensor,
    weights: PlasticityState,
    *,
    root_seed: int,
    condition: str,
    mode: RetrievalMode,
    config: ExperimentConfig,
) -> tuple[tuple[TrialRecord, ...], Tensor]:
    """Evaluate unique two-feature cues using paired external input realizations."""
    cues = two_feature_cues(patterns)
    seeds = _seed_stream(10 * root_seed + 4, len(cues) * config.retrieval_trials)
    records, representative = [], None
    for trial, ((pattern_id, cue), seed) in enumerate(
        zip(
            chain.from_iterable((item,) * config.retrieval_trials for item in cues),
            seeds,
            strict=True,
        )
    ):
        if trial % 12 == 0:
            _progress(f"    {condition}: trial {trial + 1}/{len(seeds)}")
        spikes = _run_retrieval(
            network, encoding, weights, cue, seed=seed, mode=mode, config=config
        )
        target = patterns[pattern_id]
        primary_rates = population_rates(
            spikes,
            encoding,
            start_step=config.primary_window[0],
            end_step=config.primary_window[1],
            dt_ms=config.dt_ms,
        )
        secondary_rates = population_rates(
            spikes,
            encoding,
            start_step=config.secondary_window[0],
            end_step=config.secondary_window[1],
            dt_ms=config.dt_ms,
        )
        exc_rate, inh_rate = _mean_rates(spikes, network.synapses.n_exc, config.dt_ms)
        window_rate = _max_window_exc_rate_hz(spikes, network.synapses.n_exc, config.dt_ms)
        records.append(
            TrialRecord(
                condition,
                pattern_id,
                tuple(int(feature) for feature in cue.tolist()),
                score_reconstruction(
                    primary_rates,
                    target_features=target,
                    cue_features=cue,
                    threshold_hz=config.rate_threshold_hz,
                ),
                score_reconstruction(
                    secondary_rates,
                    target_features=target,
                    cue_features=cue,
                    threshold_hz=config.rate_threshold_hz,
                ),
                exc_rate,
                inh_rate,
                window_rate,
            )
        )
        if representative is None:
            representative = spikes
    assert representative is not None
    return tuple(records), representative


def evaluate_empty_cue(
    network: Network,
    encoding: FeatureEncoding,
    weights: PlasticityState,
    *,
    root_seed: int,
    config: ExperimentConfig,
) -> dict[str, float]:
    """Record spontaneous activity after a complete reset and zero external input."""
    spikes = _run_retrieval(
        network,
        encoding,
        weights,
        torch.empty(0, dtype=torch.int64),
        seed=_seed_stream(10 * root_seed + 4, 1)[0],
        mode="normal",
        config=config,
    )
    rates = population_rates(
        spikes,
        encoding,
        start_step=config.primary_window[0],
        end_step=config.primary_window[1],
        dt_ms=config.dt_ms,
    )
    exc_rate, inh_rate = _mean_rates(spikes, network.synapses.n_exc, config.dt_ms)
    return {
        "primary_active_feature_fraction": float(
            (rates >= config.rate_threshold_hz).float().mean()
        ),
        "mean_exc_rate_hz": exc_rate,
        "mean_inh_rate_hz": inh_rate,
    }


def _summary(records: tuple[TrialRecord, ...]) -> dict[str, float]:
    def mean(path: str) -> float:
        values = []
        for record in records:
            obj: object = record
            for part in path.split("."):
                obj = getattr(obj, part)
            values.append(float(obj))
        return sum(values) / len(values)

    return {
        "primary_recovery": mean("primary.recovery"),
        "primary_fpr": mean("primary.false_positive_rate"),
        "primary_f1": mean("primary.f1"),
        "primary_exact": mean("primary.exact"),
        "primary_selectivity_hz": mean("primary.selectivity_hz"),
        "secondary_recovery": mean("secondary.recovery"),
        "secondary_fpr": mean("secondary.false_positive_rate"),
        "secondary_f1": mean("secondary.f1"),
        "mean_exc_rate_hz": mean("mean_exc_rate_hz"),
        "mean_inh_rate_hz": mean("mean_inh_rate_hz"),
    }


def run_seed(root_seed: int, config: ExperimentConfig | None = None) -> SeedResult:
    """Run all M3 arms for one paired root seed; no result changes configuration."""
    config = ExperimentConfig() if config is None else config
    network = Network(
        random_synapses(
            seed=10 * root_seed,
            n_exc=config.n_exc,
            n_inh=config.n_inh,
            fan_in_exc=config.fan_in_exc,
            fan_in_inh=config.fan_in_inh,
            ei_weight_mv=config.ei_weight_mv,
            inhibitory_weight_mv=config.inhibitory_weight_mv,
        ),
        neurons=LIFParameters(dt_ms=config.dt_ms),
    )
    encoding = random_encoding(
        seed=10 * root_seed + 1, n_exc=config.n_exc, n_features=config.n_features
    )
    patterns = grid_patterns()
    schedule = make_training_schedule(config, root_seed=root_seed, scrambled=False)
    scrambled_schedule = make_training_schedule(config, root_seed=root_seed, scrambled=True)
    training_arms: list[
        tuple[str, Literal["fixed", "hebbian", "stdp", "covariance", "selective_inhibition"], bool]
    ] = [
        ("no_update", "fixed", False),
        ("hebbian", "hebbian", False),
    ]
    if config.homeostatic_scaling:
        training_arms.append(("hebbian_scaled", "hebbian", True))
    if config.covariance_learning:
        training_arms.extend(
            (("covariance", "covariance", False), ("covariance_scrambled", "covariance", False))
        )
    if config.selective_inhibition_learning:
        training_arms.extend(
            (
                ("selective_inhibition", "selective_inhibition", False),
                ("selective_inhibition_scrambled", "selective_inhibition", False),
            )
        )
    training_arms.extend(
        (
            ("stdp", "stdp", False),
            ("scrambled", "hebbian", False),
        )
    )
    training = {}
    for name, rule, homeostatic in training_arms:
        used_schedule = (
            scrambled_schedule
            if name in ("scrambled", "covariance_scrambled", "selective_inhibition_scrambled")
            else schedule
        )
        _progress(f"seed {root_seed}: training {name}")
        training[name] = train(
            network,
            encoding,
            used_schedule,
            config.plasticity(rule),
            config,
            homeostatic=homeostatic,
        )
    arms: list[tuple[str, PlasticityState, RetrievalMode]] = [
        ("no_update", training["no_update"].plasticity, "normal"),
        ("hebbian", training["hebbian"].plasticity, "normal"),
    ]
    if config.homeostatic_scaling:
        arms.append(("hebbian_scaled", training["hebbian_scaled"].plasticity, "normal"))
    if config.covariance_learning:
        covariance_weights = training["covariance"].plasticity
        arms.extend(
            (
                ("covariance", covariance_weights, "normal"),
                ("covariance_scrambled", training["covariance_scrambled"].plasticity, "normal"),
                (
                    "covariance_shuffled_weights",
                    shuffled_ee_weights(network, covariance_weights, seed=10 * root_seed + 6),
                    "normal",
                ),
                ("covariance_no_recurrence", covariance_weights, "no_recurrence"),
            )
        )
    if config.selective_inhibition_learning:
        selective_weights = training["selective_inhibition"].plasticity
        arms.extend(
            (
                ("selective_inhibition", selective_weights, "normal"),
                (
                    "selective_inhibition_scrambled",
                    training["selective_inhibition_scrambled"].plasticity,
                    "normal",
                ),
                (
                    "selective_inhibition_shuffled_weights",
                    shuffled_selective_inhibition_weights(
                        network, selective_weights, seed=10 * root_seed + 6
                    ),
                    "normal",
                ),
                ("selective_inhibition_no_recurrence", selective_weights, "no_recurrence"),
                ("selective_inhibition_recurrence_cut", selective_weights, "recurrence_cut"),
            )
        )
    arms.extend(
        (
            ("stdp", training["stdp"].plasticity, "normal"),
            ("scrambled", training["scrambled"].plasticity, "normal"),
            (
                "shuffled_weights",
                shuffled_ee_weights(
                    network, training["hebbian"].plasticity, seed=10 * root_seed + 6
                ),
                "normal",
            ),
            ("no_recurrence", training["hebbian"].plasticity, "no_recurrence"),
            ("recurrence_cut", training["hebbian"].plasticity, "recurrence_cut"),
        )
    )
    records, summaries, representative = [], {}, None
    for name, weights, mode in arms:
        _progress(f"seed {root_seed}: evaluating {name}")
        arm_records, arm_spikes = evaluate_condition(
            network,
            encoding,
            patterns,
            weights,
            root_seed=root_seed,
            condition=name,
            mode=mode,
            config=config,
        )
        records.extend(arm_records)
        summaries[name] = _summary(arm_records)
        if name == "hebbian":
            representative = arm_spikes
    assert representative is not None
    empty_cue_summary = evaluate_empty_cue(
        network, encoding, training["hebbian"].plasticity, root_seed=root_seed, config=config
    )
    return SeedResult(
        root_seed,
        summaries,
        tuple(records),
        training,
        representative,
        empty_cue_summary,
        encoding,
        network.synapses.source.clone(),
        network.synapses.target.clone(),
        training["hebbian"].plasticity.weight_mv.clone(),
    )


def save_seed_result(result: SeedResult, config: ExperimentConfig, output_dir: Path) -> None:
    """Persist machine-readable summaries plus replay-relevant tensors for one seed."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": asdict(config),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "result": result.summary_dict(),
    }
    (output_dir / f"seed-{result.root_seed}-summary.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True)
    )
    torch.save(
        {
            "encoding_populations": result.encoding.populations,
            "topology_source": result.topology_source,
            "topology_target": result.topology_target,
            "final_hebbian_weights": result.final_hebbian_weights,
            "representative_hebbian_spikes": result.representative_spikes,
        },
        output_dir / f"seed-{result.root_seed}-artifacts.pt",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3 experiment 001 for one paired root seed.")
    parser.add_argument("--seed", type=int, default=100, help="root seed; evaluation uses 100–119")
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment-001"))
    parser.add_argument(
        "--smoke", action="store_true", help="small mechanics run; not the reference protocol"
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="save the representative retrieval plot (requires .[viz])",
    )
    parser.add_argument("--dt-ms", type=float, default=None, help="override integration dt (ms)")
    parser.add_argument(
        "--homeostatic-scaling",
        action="store_true",
        help="add the homeostatic-scaled v2 arm alongside the v1 arms",
    )
    parser.add_argument(
        "--ee-l1-target-mv", type=float, default=None, help="E->E L1 target per exc cell"
    )
    parser.add_argument(
        "--covariance-learning",
        action="store_true",
        help="add the exploratory covariance-learning v3 arms",
    )
    parser.add_argument(
        "--eta-covariance-mv", type=float, default=None, help="covariance update size (mV)"
    )
    parser.add_argument(
        "--selective-inhibition-learning",
        action="store_true",
        help="add exploratory local E→I/I→E selective-inhibition arms",
    )
    parser.add_argument(
        "--eta-ei-mv", type=float, default=None, help="E→I association update size (mV)"
    )
    parser.add_argument(
        "--eta-ie-release-mv",
        type=float,
        default=None,
        help="co-active I→E release-from-inhibition update size (mV)",
    )
    parser.add_argument(
        "--ei-weight-mv",
        type=float,
        default=None,
        help="initial fixed E→I weight (mV); use only in a versioned exploratory circuit run",
    )
    parser.add_argument(
        "--ei-weight-max-mv",
        type=float,
        default=None,
        help="upper bound for plastic E→I weights (mV)",
    )
    parser.add_argument("--train-epochs", type=int, default=None, help="override training epochs")
    parser.add_argument(
        "--retrieval-trials", type=int, default=None, help="override retrieval realizations"
    )
    args = parser.parse_args()
    overrides: dict[str, object] = {}
    if args.smoke:
        overrides.update(train_epochs=1, retrieval_trials=1, scramble_proposals=20)
    if args.dt_ms is not None:
        overrides["dt_ms"] = args.dt_ms
    if args.homeostatic_scaling:
        overrides["homeostatic_scaling"] = True
        if args.ee_l1_target_mv is not None:
            overrides["ee_l1_target_mv"] = args.ee_l1_target_mv
    if args.covariance_learning:
        overrides["covariance_learning"] = True
        if args.eta_covariance_mv is not None:
            overrides["eta_covariance_mv"] = args.eta_covariance_mv
    if args.selective_inhibition_learning:
        overrides["selective_inhibition_learning"] = True
        if args.eta_ei_mv is not None:
            overrides["eta_ei_mv"] = args.eta_ei_mv
        if args.eta_ie_release_mv is not None:
            overrides["eta_ie_release_mv"] = args.eta_ie_release_mv
    if args.ei_weight_mv is not None:
        overrides["ei_weight_mv"] = args.ei_weight_mv
    if args.ei_weight_max_mv is not None:
        overrides["ei_weight_max_mv"] = args.ei_weight_max_mv
    if args.train_epochs is not None:
        overrides["train_epochs"] = args.train_epochs
    if args.retrieval_trials is not None:
        overrides["retrieval_trials"] = args.retrieval_trials
    config = ExperimentConfig(**overrides)
    result = run_seed(args.seed, config)
    save_seed_result(result, config, args.output)
    _progress(f"seed {args.seed}: done")
    if args.plot:
        from .plotting import plot_retrieval

        plot_retrieval(
            result.representative_spikes,
            result.encoding,
            dt_ms=config.dt_ms,
            cue_ms=config.cue_ms,
            output=args.output / f"seed-{result.root_seed}-hebbian-retrieval.png",
        )
    print(json.dumps(result.summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
