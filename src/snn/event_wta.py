"""Event-WTA v2 encoder (experiment 033): competition from inhibition, not top-k.

Mechanisms (each a documented departure from experiment 026):

* Feedforward inhibition. One inhibitory cell receives the same input spikes
  through weights ``m`` that track the mean feature weight vector; it subtracts
  ``g_ff * m . s_in`` from every feature cell, removing common-mode drive.
* Fast population-proportional lateral inhibition. Each input step is split
  into ``micro`` voltage-integration micro-steps. Every feature spike in a
  micro-step is relayed by an inhibitory population that delivers ``g_lat``
  of hyperpolarising current to every feature cell in the next micro-step.
* Reset to zero after a spike; voltage is bounded below by ``-v_floor``.
* Adaptive thresholds (Diehl & Cook style): ``theta_j`` grows by ``theta_plus``
  per spike during training and decays with time constant ``tau_theta``
  presentations. It is frozen at evaluation.
* Per-sample, post-spike-gated instar learning: a feature moves toward the
  normalised presynaptic trace of a sample only in proportion to its *own*
  spike count for that sample. There is no batch-mean association.
* Normalised-LMS label readout (output-local delta rule).

Simulation is dense and batched (many independent presentations in parallel),
which is an implementation convenience. Event counts describe this reference
simulation; they are not energy measurements.
"""

from dataclasses import asdict, dataclass

import torch
from torch import Tensor
from torch.nn.functional import normalize, one_hot


@dataclass(frozen=True)
class WTAConfig:
    width: int = 1024
    steps: int = 8
    micro: int = 4
    trace_decay: float = 0.8
    theta0: float = 1.0
    g_ff: float = 1.0
    g_lat: float = 1.0  # absolute current per relayed spike
    v_floor: float = 1.0  # absolute lower voltage bound (positive number)
    theta_plus: float = 0.0  # absolute threshold increment per spike
    tau_theta: float = 1.0e4  # presentations
    lr: float = 0.2
    mean_rate: float = 0.1  # running-average rate for the FF inhibitory weights
    epochs: int = 3
    batch: int = 256
    # Readout input code. "rate": spike count / steps (experiment-033 protocol).
    # "slow_synapse": each feature spike opens a non-decaying synaptic current at
    # the readout that persists to the end of the window, so the readout
    # integrates sum_spikes (remaining micro-steps / total); early spikes weigh more.
    readout_code: str = "rate"
    # Plasticity gate. "spike": every post-synaptic spike gates the instar update
    # (experiment-033 protocol). "uninhibited": only spikes emitted before the cell
    # has received any lateral inhibition in the current presentation gate it
    # (a per-cell local state bit; exploratory diagnostic variant).
    learn_gate: str = "spike"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class WTAState:
    weights: Tensor  # [width, inputs], unit-norm rows, nonnegative
    ff: Tensor  # [inputs], feedforward inhibitory weights
    theta: Tensor  # [width]


@dataclass
class EventStats:
    examples: int = 0
    input_spikes: int = 0
    feature_spikes: int = 0
    lateral_inhibitory_spikes: int = 0
    ff_inhibitory_steps: int = 0
    synaptic_events: int = 0
    steps: int = 0
    silent_examples: int = 0
    active_features_sum: int = 0

    def add(self, other: "EventStats") -> None:
        for key, value in vars(other).items():
            if key != "steps":
                setattr(self, key, getattr(self, key) + value)
        self.steps = other.steps

    def as_dict(self) -> dict:
        out = dict(vars(self))
        n = max(self.examples, 1)
        out["active_features_per_example"] = self.active_features_sum / n
        out["feature_spikes_per_example"] = self.feature_spikes / n
        out["input_spikes_per_example"] = self.input_spikes / n
        out["synaptic_events_per_example"] = self.synaptic_events / n
        out["silent_fraction"] = self.silent_examples / n
        return out


def init_state(x: Tensor, config: WTAConfig, *, seed: int) -> WTAState:
    """Sample unit-norm prototypes from training images (as experiment 025)."""
    if x.ndim != 2 or len(x) < config.width or torch.any((x < 0) | (x > 1)):
        raise ValueError("x must be [examples, inputs] in [0, 1] with at least width rows")
    generator = torch.Generator().manual_seed(seed)
    weights = normalize(
        x[torch.randperm(len(x), generator=generator)[: config.width]].clone(), dim=1
    )
    return WTAState(
        weights=weights, ff=weights.mean(0), theta=torch.zeros(config.width, dtype=x.dtype)
    )


@torch.no_grad()
def simulate(
    x: Tensor,
    state: WTAState,
    config: WTAConfig,
    *,
    generator: torch.Generator | None,
    slow_synapse: bool = False,
    uninhibited_only: bool = False,
) -> tuple[Tensor, Tensor, EventStats]:
    """Run one presentation per row of ``x``.

    Returns ``(counts, trace_mean, stats)`` where ``counts`` are per-feature
    spike counts over ``steps * micro`` micro-steps and ``trace_mean`` is the
    time-averaged presynaptic trace (the local signal used for learning).
    With ``slow_synapse`` the first value is instead the time-weighted spike
    drive integrated by a readout with persistent synaptic currents. With
    ``uninhibited_only`` it is the count of spikes emitted before the cell
    received any lateral inhibition in this presentation (learning gate).
    """
    batch, inputs = x.shape
    width = state.weights.shape[0]
    effective = state.weights - config.g_ff * state.ff[None, :]  # [width, inputs]
    threshold = (config.theta0 + state.theta)[None, :]
    voltage = torch.zeros(batch, width, dtype=x.dtype)
    counts = torch.zeros(batch, width, dtype=x.dtype)
    trace = torch.zeros_like(x)
    trace_sum = torch.zeros_like(x)
    lateral = torch.zeros(batch, 1, dtype=x.dtype)  # relayed spikes, previous micro-step
    stats = EventStats(examples=batch, steps=config.steps * config.micro)
    total_micro = config.steps * config.micro
    slow = torch.zeros_like(counts) if slow_synapse else None
    early = torch.zeros_like(counts) if uninhibited_only else None
    inhibited = torch.zeros(batch, 1, dtype=torch.bool)
    tick = 0
    for _ in range(config.steps):
        spikes_in = (torch.rand(x.shape, generator=generator, dtype=x.dtype) < x).to(x.dtype)
        trace.mul_(config.trace_decay).add_(spikes_in)
        trace_sum.add_(trace)
        current = (spikes_in @ effective.T) / config.micro
        n_in = int(spikes_in.sum())
        stats.input_spikes += n_in
        # each input spike fans out to every feature and to the FF cell;
        # the FF cell broadcasts to every feature when it receives any input.
        stats.synaptic_events += n_in * (width + 1)
        ff_active = int((spikes_in.sum(1) > 0).sum())
        stats.ff_inhibitory_steps += ff_active
        stats.synaptic_events += ff_active * width
        for _ in range(config.micro):
            voltage.add_(current).sub_(config.g_lat * lateral)
            voltage.clamp_(min=-config.v_floor)
            fired = voltage >= threshold
            voltage.masked_fill_(fired, 0.0)
            fired_f = fired.to(x.dtype)
            counts.add_(fired_f)
            if slow is not None:
                slow.add_(fired_f, alpha=(total_micro - tick) / total_micro)
            if early is not None:
                early.add_(fired_f * (~inhibited).to(x.dtype))
            tick += 1
            lateral = fired_f.sum(1, keepdim=True)
            inhibited |= lateral > 0
            n_fired = int(lateral.sum())
            stats.feature_spikes += n_fired
            stats.lateral_inhibitory_spikes += n_fired
            # feature -> inhibitory relay (1) + inhibitory -> all features (width)
            stats.synaptic_events += n_fired * (1 + width)
    active = (counts > 0).sum(1)
    stats.active_features_sum = int(active.sum())
    stats.silent_examples = int((active == 0).sum())
    first = slow if slow is not None else (early if early is not None else counts)
    return first, trace_sum / config.steps, stats


@torch.no_grad()
def learn(
    x: Tensor,
    config: WTAConfig,
    *,
    seed: int,
    log_every: int = 0,
) -> tuple[WTAState, dict]:
    """Train the encoder; returns the state and label-free training diagnostics."""
    state = init_state(x, config, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    width = config.width
    usage = torch.zeros(width, dtype=torch.float64)
    total = EventStats(steps=config.steps * config.micro)
    history = []
    for epoch in range(config.epochs):
        epoch_stats = EventStats(steps=config.steps * config.micro)
        for i, ids in enumerate(torch.randperm(len(x), generator=generator).split(config.batch)):
            counts, trace_mean, stats = simulate(
                x[ids],
                state,
                config,
                generator=generator,
                uninhibited_only=config.learn_gate == "uninhibited",
            )
            epoch_stats.add(stats)
            usage += (counts > 0).sum(0).to(torch.float64)
            # Per-sample post-spike-gated instar: dw_j = lr * sum_n s_jn (u_n - w_j) / sum_n s_jn.
            target = normalize(trace_mean, dim=1)
            per_cell = counts.sum(0)
            moved = per_cell > 0
            if moved.any():
                pull = counts.T @ target  # [width, inputs], each sample weighted by own spikes
                step = pull[moved] / per_cell[moved, None] - state.weights[moved]
                state.weights[moved] += config.lr * step
                state.weights = normalize(state.weights.clamp_min(0), dim=1)
            # FF inhibitory cell tracks the mean feature weight vector.
            state.ff.mul_(1 - config.mean_rate).add_(config.mean_rate * state.weights.mean(0))
            # Adaptive thresholds: +theta_plus per spike, exponential decay per presentation.
            if config.theta_plus > 0:
                state.theta.mul_(torch.exp(torch.tensor(-len(ids) / config.tau_theta)))
                state.theta.add_(config.theta_plus * per_cell)
            if not torch.isfinite(state.weights).all():
                raise FloatingPointError("encoder weights became non-finite")
            if log_every and i % log_every == 0:
                print(
                    f"epoch {epoch} batch {i} active/ex {stats.active_features_sum / len(ids):.2f} "
                    f"silent {stats.silent_examples / len(ids):.3f} "
                    f"theta_mean {float(state.theta.mean()):.3f}",
                    flush=True,
                )
        history.append(
            {
                "epoch": epoch,
                **epoch_stats.as_dict(),
                "theta_mean": float(state.theta.mean()),
                "theta_max": float(state.theta.max()),
            }
        )
        total.add(epoch_stats)
    diagnostics = {
        "train_usage_fraction": float((usage > 0).double().mean()),
        "train_usage_gini": gini(usage),
        "epochs": history,
    }
    return state, diagnostics


@torch.no_grad()
def encode(x: Tensor, state: WTAState, config: WTAConfig, *, seed: int, batch: int = 512):
    """Frozen-threshold inference; returns the readout code and event stats."""
    generator = torch.Generator().manual_seed(seed)
    rows, total = [], EventStats(steps=config.steps * config.micro)
    for part in x.split(batch):
        slow = config.readout_code == "slow_synapse"
        counts, _, stats = simulate(part, state, config, generator=generator, slow_synapse=slow)
        rows.append(counts if slow else counts / config.steps)
        total.add(stats)
    return torch.cat(rows), total


def gini(values: Tensor) -> float:
    """Gini coefficient of nonnegative usage counts (0 = perfectly even)."""
    v = values.to(torch.float64).flatten().sort().values
    n = len(v)
    if n == 0 or float(v.sum()) == 0.0:
        return 1.0
    index = torch.arange(1, n + 1, dtype=torch.float64)
    return float((2 * (index * v).sum() / (n * v.sum())) - (n + 1) / n)


# histogram bins of "examples on which a feature fired": [0], [1,2), [2,5), ... [1000, inf)
USAGE_EDGES = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


def usage_diagnostics(rates: Tensor) -> dict:
    """Label-free sparsity / diversity diagnostics from evaluation spikes."""
    active = rates > 0
    per_feature = active.sum(0).to(torch.float64)
    edges = torch.tensor(USAGE_EDGES, dtype=torch.float64)
    hist = torch.bincount(
        torch.bucketize(per_feature, edges, right=True), minlength=len(USAGE_EDGES) + 1
    )
    return {
        "active_per_example_mean": float(active.sum(1).double().mean()),
        "active_per_example_median": float(active.sum(1).double().median()),
        "silent_fraction": float((active.sum(1) == 0).double().mean()),
        "feature_usage_fraction": float((per_feature > 0).double().mean()),
        "usage_gini": gini(per_feature),
        "usage_histogram_examples_per_feature": [int(v) for v in hist.tolist()],
        "usage_histogram_lower_edges": [0, *USAGE_EDGES],
        "rate_per_active_feature": float(rates.sum() / active.sum().clamp_min(1)),
    }


@torch.no_grad()
def learn_nlms_readout(
    h: Tensor,
    labels: Tensor,
    *,
    epochs: int = 20,
    lr: float = 0.5,
    eps: float = 1e-3,
    seed: int = 0,
    batch: int = 128,
) -> Tensor:
    """NLMS delta rule: dV = lr * (t - y) h / (eps + ||h||^2), per sample.

    ``||h||^2`` is the summed squared presynaptic input at each output neuron,
    so the step is local to that output neuron. A minibatch averages per-sample
    updates. Raises if any weight becomes non-finite.
    """
    if len(h) != len(labels) or labels.dtype != torch.int64:
        raise ValueError("one int64 label per example required")
    generator = torch.Generator().manual_seed(seed)
    weights = torch.zeros(h.shape[1], 10, dtype=h.dtype)
    targets = one_hot(labels, 10).to(h.dtype)
    norms = eps + (h * h).sum(1, keepdim=True)
    for _ in range(epochs):
        for ids in torch.randperm(len(h), generator=generator).split(batch):
            pre = h[ids]
            error = (targets[ids] - pre @ weights) / norms[ids]
            weights += lr * pre.T @ error / len(ids)
    if not torch.isfinite(weights).all():
        raise FloatingPointError("NLMS readout weights became non-finite")
    return weights


def calibrate_theta0(x: Tensor, config: WTAConfig, *, seed: int, samples: int = 1024) -> float:
    """Label-free: best-matching centroid reaches theta0 in about two input steps.

    Uses the expected per-step current (pixel probabilities) of the initial
    prototypes after feedforward inhibition, median over sampled images.
    """
    state = init_state(x, config, seed=seed)
    generator = torch.Generator().manual_seed(seed + 1000)
    probe = x[torch.randperm(len(x), generator=generator)[:samples]]
    drive = probe @ (state.weights - config.g_ff * state.ff[None, :]).T
    return float(2.0 * drive.max(1).values.median())
