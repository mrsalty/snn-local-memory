# Experiment 002 — homeostatically-scaled Hebbian association retrieval

Status: **v2 reference evaluation executed (seeds 100–119); negative result recorded**.

This is a versioned follow-up to experiment 001, not a silent re-tuning of it.

## Result (v2, 20 seeds)

The homeostatic mechanism worked as designed but did not produce selective
completion. Seed-level means across the 20 held-out seeds:

| Arm | E rate | I rate | recovery | FPR | F1 | E→E weight at 8 mV |
| --- | --- | --- | --- | --- | --- | --- |
| hebbian (unscaled ablation) | 291 Hz | 153 Hz | 1.0 | 1.0 | 0.25 | 0.96 |
| **hebbian_scaled** | **1.8 Hz** | **0 Hz** | **0.0** | **0.0** | **0.0** | **0.00** |
| no-update baseline | 1.8 Hz | 0 Hz | 0.0 | 0.0 | 0.0 | 0.00 |

- Scaling **eliminated the saturation** (E→E weight at the 8 mV bound dropped
  from 0.96 to 0.00) and **restored stability** (max 50 ms window rate 12.9 Hz
  vs 333.7 Hz for the unscaled arm).
- But the scaled arm is **indistinguishable from the no-learning baseline**:
  only the two cued features fire (`active_features = 2`), so recovery and FPR
  are both 0. The v2 criteria are not met (recovery 0 < 0.5; F1 vs hebbian is
  −0.25 < +0.1).

Interpretation: removing the saturation confound exposes the second side of the
gain-balance problem. The 20 mV L1 budget equals the *initial* per-cell drive, so
divisive scaling renormalizes back to that level every presentation and leaves
the Hebbian rule **no headroom** — associative strength cannot grow. At that
budget the base recurrent wiring is already sub-threshold for completing a
pattern (no-update is equally silent).

## Development-seed pilot result

Sweeping the per-cell budget on development seeds 0–2 (`--targets 40 100 160`)
found **no selective-completion regime**:

| target | recovery | FPR | active features | mean E (recall) | max 50 ms window (train) |
| --- | --- | --- | --- | --- | --- |
| 40 mV | 0.0 | 0.0 | 2 | 1.8 Hz | 14.7 Hz |
| 100 mV | 0.0 | 0.0 | 2 | 2.2 Hz | 32.9 Hz |
| 160 mV | 0.0 | 0.0 | 2 | 2.0 Hz | **338.0 Hz** |

`active_features` stays pinned at 2 (the two cued features) and recovery stays 0
at every budget, while the weight ceiling stays untouched (`up_frac` 0.00). The
budget is not the lever: it only moves the scaled arm between "too weak to
propagate" (40–100 mV) and "training-time hyperactive but still non-selective at
recall" (160 mV, max 50 ms window 338 Hz during training). Scaling still prevents
weight saturation, but symmetric positive-only Hebbian does not sculpt the
cue→target structure that completion requires.

## Why a second version

Experiment 001 ran the full 20-seed reference evaluation (root seeds 100–119) and
returned a **negative result with an instability confound**, not a clean memory
signal. In the trained arm the symmetric Hebbian rule drove 78.6–100 % of the
12 800 plastic E→E edges to the 8 mV upper bound, so a partial cue ignited the
whole network: mean excitatory rate ≈ 291 Hz (inhibitory ≈ 153 Hz), recovery
trivially 1.0, **distractor FPR 1.0**, and `stable = false`. The
`shuffled_weights` control reproduced the trained arm exactly, which proves the
learned weights carried no association-specific structure — the rule saturated
before it encoded anything.

That failure mode ("nonspecific Hebbian saturation / global activation") is the
one anticipated in the 001 protocol. The fix tested here is the mechanism the
same protocol names as an acceptable, reportable next step: a strictly local
homeostatic constraint on the plastic weights.

## Mechanism under test

Postsynaptic **synaptic scaling** in the sense of Turrigiano and Nelson (2004):
slow, multiplicative homeostasis that keeps a neuron's total drive inside a
stable operating range. Concretely, after every training presentation, each
excitatory postsynaptic cell's incoming E→E weights are **divisively rescaled**
so their L1 sum equals `ee_l1_target_mv` (default 20 mV = `fan_in_exc` 40 ×
initial E→E weight 0.5 mV), then re-clamped to `[weight_min_mv, weight_max_mv]`.

- Only the plastic E→E subgraph is rescaled. Fixed E→I and I→* weights are
  returned unchanged.
- A cell whose E→E budget is already zero is left unchanged (no division by zero).
- The Hebbian update itself is unchanged: scaling is applied between
  presentations, i.e. 300 ms of updates for one rescale, so homeostasis is slow
  relative to the per-step learning rule.

### Locality definition

The rescale reads, for each postsynaptic excitatory neuron, only that neuron's
own incoming plastic weights (`network.synapses` E→E edge list). It uses no
labels, no ground-truth patterns, no reconstruction scores, no decoder output
and no global signal. It does not gate or select weights by feature identity.

## Changes versus experiment 001

Parameter table additions (all other reference values unchanged):

| Field | Default | Meaning |
| --- | --- | --- |
| `homeostatic_scaling` | `False` | enable the scaled `hebbian_scaled` arm |
| `ee_l1_target_mv` | `20.0` | per-cell L1 budget for incoming E→E weights; default preserves the initial total drive |

Arms: a new primary arm `hebbian_scaled` runs the same symmetric Hebbian rule as
`hebbian` plus the scaling step. The unscaled `hebbian` arm is retained and now
serves as the **ablation**. All other arms (no-update, scrambled, shuffled
weights, no-recurrence, recurrence-cut, empty-cue, stdp) are unchanged.

Harness changes bundled with this version:

1. Homeostatic scaling mechanism and the `hebbian_scaled` arm.
2. A parallel seed driver (`scripts/run_experiment_batch.py`) that runs root
   seeds across cores with bit-identical results; no scientific change.
3. `--dt-ms` threading fix: `run_seed` now constructs the neuron/network timing
   from `config.dt_ms`, so the Δt = 0.5 ms replication integrates at 0.5 ms
   (physical 1 ms delay and 2 ms refractory preserved). Previously the harness
   step count changed but the neuron dt remained 1 ms.

## Pre-registered decision criteria (v2)

Evaluate the `hebbian_scaled` arm in the primary window on the same 48
two-feature cues and the same 20 held-out root seeds (100–119):

1. Mean seed-level recovery ≥ 0.5 and mean distractor FPR ≤ 0.1.
2. Mean seed-level uncued F1 of `hebbian_scaled` exceeds the unscaled
   `hebbian` ablation by ≥ 0.1 (the key test that scaling, not the Hebbian term
   alone, produces the selective completion).
3. No high-activity instability in the scaled arm (mean E ≤ 100 Hz in any full
   50 ms window; finite state).
4. As secondary evidence, the scaled arm's F1 also exceeds no-update, scrambled,
   shuffled-weights and no-recurrence by ≥ 0.1 with a positive paired-bootstrap
   lower bound (98.75 % per interval, generator seed 1007, 10 000 resamples).

These criteria mirror 001 with `hebbian_scaled` as primary and `hebbian` added as
a control. They are recorded here **before** running so the comparison is not
chosen after seeing the data. The v1 `decision.py` still reports the original
`hebbian` decision unchanged; wiring these v2 criteria into the decision tool is
a separate follow-up.

## Running

Reference v2 evaluation (20 seeds, parallel):

```sh
.venv/bin/python scripts/run_experiment_batch.py --start 100 --count 20 \
    --workers 8 --homeostatic-scaling --output outputs/experiment-002
```

Δt = 0.5 ms replication:

```sh
.venv/bin/python scripts/run_experiment_batch.py --start 100 --count 20 \
    --workers 8 --dt-ms 0.5 --homeostatic-scaling --output outputs/experiment-002-dt05
```

Mechanics smoke (one epoch, one retrieval realization, 20 scramble proposals):

```sh
.venv/bin/python -m snn.experiment --smoke --homeostatic-scaling --output outputs/experiment-002-smoke
```

Development-seed pilot for the per-cell budget (never on seeds 100–119):

```sh
.venv/bin/python scripts/run_homeostatic_pilot.py --targets 20 40 80 120 200 --workers 8
```

## Interpretation and caveats

- A lower `ee_l1_target_mv` tames gain but can also silence the network; the
  20 mV default is the initial-drive-preserving choice, not a tuned value. Do not
  sweep the target against reconstruction scores and then select the best — that
  is target-peeking. Any exploratory setting must be reported with all tried
  values and confirmed on fresh held-out seeds.
- The budget sweep shows a higher `ee_l1_target_mv` is not the fix: symmetric,
  positive-only, all-pairs Hebbian plus divisive scaling produces no selective
  completion at any tested budget (recovery 0, `active_features` pinned at 2; the
  160 mV budget is already training-unstable). Next steps: (a) an **oracle-weight
  probe** to check whether the topology/encoding can express cue→target
  completion at all, and (b) adding a depressive/competitive term
  (covariance/BCM or weight-dependent multiplicative STDP) to the associative
  rule, one mechanism per version.
- The strongest alternative/companion mechanism, documented for a future version,
  is **inhibitory STDP for E/I balance** (Vogels, Sprekeler, Zenke, Clopath &
  Gerstner, 2011), which targets the runaway E/I imbalance directly but requires
  making the I→E edge class plastic. Introduce one mechanism per version with an
  ablation, per the 001 protocol.