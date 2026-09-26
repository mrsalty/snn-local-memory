# Experiment 007 — spiking BCPNN associative memory

Status: **standalone mechanics baseline; no held-out result claimed**.

## Question

Can the published BCPNN Bayesian-Hebbian association rule, with stochastic
Poisson spiking and modular competition, complete a partially cued pattern on the
project's eight grid patterns — implemented as its own model, separate from the
LIF circuit?

Experiment [006](006_bcpnn_rate_baseline.md) tested the BCPNN probability-ratio
rule with deterministic rate units on the same task. This experiment keeps the
association rule and adds the two ingredients that distinguish the published
spiking architecture: units emit stochastic Poisson spikes, and units inside a
module compete through a soft winner-take-all.

This implements the first, architecture-track step of the
[spiking BCPNN design note](../spiking-bcpnn-design.md): reproduce the modular
spiking BCPNN on the eight grid patterns, unchanged except for the pattern source
and evaluation, and score cue-time completion and post-cue persistence
separately.

## Separate from the LIF circuit

This is deliberately a different model class, not a new plasticity rule for
`src/snn/lif.py` and `src/snn/network.py`. It does not reuse LIF membrane
dynamics, the sparse E/I edge list, or the M2 rules. The two architectures differ
in more than the update rule: BCPNN units are stochastic Poisson spikers grouped
into competing modules, and its effective weights are signed, which the current
positive-only E→E synapses cannot represent. Building the reference separately
isolates the architecture question from the separate question of whether a local
rule can learn useful weights in the existing graph.

## Mechanism

Fixed architecture, all supplied and none learned:

- 16 features, one per grid cell.
- **Modules** are the four diagonals of the 4×4 grid: feature `r * 4 + c` joins
  module `(r - c) mod 4`. Two features on the same diagonal never share a row or
  column, so they never co-occur in the eight row/column patterns, while every
  pattern holds exactly one active feature per module. The partition is a fixed
  architectural choice and is the one place where the design uses the task's
  exclusion structure (see Limitations).

Local traces:

- Each feature keeps a **marginal** activity probability `p_i`.
- Each pair keeps a **joint** activity probability `p_ij`.
- The **effective weight** is `w_ij = log(p_ij / (p_i p_j))`: positive when the
  pair co-occurs more than chance, strongly negative when it never co-occurs.
- The **bias** is the Bernoulli log-odds `b_i = log(p_i / (1 - p_i))`.

Training, local and spike-only:

- Each presentation samples `Poisson(spike_rate)` spikes for the presented
  pattern's features and none for the others; a feature is active when it emits
  at least one spike. With `spike_rate = 10` the at-least-one-spike probability is
  ≈ 1, so the sampled activity is a stochastic realization of the pattern.
- The marginal is the mean active probability of each feature and the joint the
  mean co-active probability of each pair, estimated from spikes only. No label,
  target, or global activity measure enters the estimate.

Recall, spike-driven:

- Cue features are clamped active.
- Every other feature receives support `b_i + Σ_j w_ij a_j`, competes through a
  soft winner-take-all inside its module (`softmax(support / temperature)`), and
  emits Poisson spikes that drive the next step.
- The readout is the mean active probability of each feature across `steps`; a
  feature is recalled when that value is at least 0.5.
- For post-cue persistence the cue is held for `cue_steps` steps and then
  released; the remaining steps test whether the recruited pattern sustains
  itself through recurrence alone.

## Run

```sh
.venv/bin/python scripts/run_bcpnn_spiking_probe.py
.venv/bin/python -m pytest tests/test_bcpnn_spiking.py -q
```

## Initial evidence

On the eight grid patterns and all 48 two-feature cues, with the default
parameters and seed 0:

| quantity | spiking BCPNN (007) | rate baseline (006) |
| --- | ---: | ---: |
| cue-time completion | 48 / 48 | 48 / 48 |
| post-cue persistence | 48 / 48 | not measured |
| weight, same row | +0.692 | +0.693 |
| weight, never co-occur | −11.03 | −11.04 |
| mean marginal | 0.250 | 0.250 |

The sampled spiking weights reproduce the rate baseline to within 0.06 in the
largest off-diagonal entry, and every cue is completed exactly. After the cue is
released the full pattern is still read out exactly on every cue, so the recruited
assembly is sustained by recurrence rather than by the clamped input. Poisson
sampling and modular competition do not disturb the association structure on this
task.

## Measured performance and limits

Exploratory probes at development scale (not part of a versioned protocol), using
the default model and seed handling:

| probe | result |
| --- | --- |
| 20 seeds, clean cues | cue-time and post-cue exact both 1.000 (minimum over seeds) |
| cue held 20 of 1000 steps | post-cue exact 1.000 (stable attractor, no drift) |
| temperature 0.25–2.0 | exact 1.000; at 4.0 → 0.942 |
| `spike_rate` ≥ 2 | exact 1.000; at 1.0 → 0.750 |
| one spurious cue feature | exact 0.512, ≈ 0.97 extra features recruited |
| two spurious cue features | exact 0.188 |
| compute | fit ≈ 1 ms, 48 recalls ≈ 32 ms on a 16×16 weight matrix |

The 48/48 headline is not a general capacity result. The eight grid patterns are
degenerate: all 48 co-occurring pairs co-occur in *exactly one* pattern
(`p_ij = 1/8`) and the other 72 pairs never co-occur (`p_ij = 0`). No two-feature
cue is ambiguous and the effective weights are maximally separated (`+ln 2`
versus `≈ −11`). On random patterns with the same one-feature-per-module
structure, exact completion falls off quickly as more patterns are stored:

| stored patterns | ambiguous cues | exact | exact, unambiguous cues | free features recovered |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.12 | 0.775 | 0.969 | 0.775 |
| 8 | 0.24 | 0.550 | 0.776 | 0.838 |
| 16 | 0.44 | 0.329 | 0.456 | 0.678 |
| 32 | 0.69 | 0.144 | 0.147 | 0.576 |
| 64 | 0.94 | 0.054 | 0.067 | 0.555 |

"Free features recovered" is the fraction of the two non-cue pattern features
that read out active. Ambiguity is only part of the story: even on unambiguous
cues, exact completion drops to 0.78 at 8 patterns and 0.46 at 16. The remaining
failure is *confusion, not silence*: the soft winner-take-all selects a winner in
every module at every size (silent modules 0.00), and the mean number of modules
whose winner is the pattern's own feature falls from 3.30 of 4 at 8 patterns to
2.42 of 4 at 64, with ≈ 0.9–2.0 extra features recruited per cue. Chance
co-occurrence raises `p_ij` and weakens the negative suppression term, so a
competing feature from an overlapping stored pattern wins its module.

This is a far better-behaved failure mode than the LIF circuit's: recall never
falls silent and never goes globally active, and the error is bounded to one
per-module winner choice. What limits capacity is pattern overlap, not gain.

## Limitations and what this does not claim

- No reproduction of Ravichandran, Lansner & Herman (2024). Their system has
  modular input/hidden/reconstruction populations, activity-dependent structural
  rewiring, and MNIST; this module has none of those.
- No LIF dynamics, no hidden representation learning, and no occlusion task. The
  features are still the fixed grid encoder.
- The modular competition is not learned and, by construction, matches the task's
  exclusion structure. A general BCPNN would not be handed that partition, so
  this is a task-shaped simplification, not a general result.
- The trace estimate is a batch average over presentations. It is the value an
  online local trace converges to, but it is not itself an online trace.

## Interpretation

A positive result here validates only the BCPNN association rule with spiking
units and modular competition on the existing task. The open architecture
question — how to carry BCPNN's *signed* couplings into the positive-only E→E LIF
graph, where negative associations must be realized through the E/I motif —
remains a separate step.

The capacity of this model is measured under a frozen protocol in
[experiment 008](008_bcpnn_capacity.md).

## References

- Ravichandran, N., Lansner, A. & Herman, P. (2024). [Spiking representation
  learning for associative memories](https://doi.org/10.3389/fnins.2024.1439414).
  *Frontiers in Neuroscience*, 18, 1439414.
- Lansner, A., Knoblauch, A., Ravichandran, N. B. & Herman, P. (2026 preprint).
  [Benchmarking local Hebbian learning rules for memory storage and prototype
  extraction](https://borowiecki.dev/pdf/2605.01074).
