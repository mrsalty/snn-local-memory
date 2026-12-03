# Team experiment — SHD temporal track: online local learning vs BPTT and a GRU

## Question

When timing carries the information, can an ALIF spiking network trained online
with a local rule (e-prop) match a conventional recurrent network (GRU) trained
with backpropagation through time (BPTT)? This is the temporal leg of the gate-4
"concrete advantage" search in
[research_scaling_assessment_2026.md](../research_scaling_assessment_2026.md) and
[029](029_continual_or_temporal_advantage.md).

## Predeclared protocol (fixed before any run)

**Data.** Spiking Heidelberg Digits (SHD), `shd_train.h5` / `shd_test.h5` from
zenkelab.org (MD5 `d47c9825…`, `3062a80e…` match the published sums). 20 classes.
Binned into 100 bins of 10 ms over [0, 1.0) s × all 700 channels, values are spike
counts per bin (max 6, not clipped). Events after 1.0 s are dropped (10,941 of 64.0M
train events, 742 of 18.6M test events). Validation is **speaker-disjoint**: train
speaker 9 (827 samples, the speaker closest to 10% of train) is held out; 7,329
samples remain for training. Test is the official 2,264-sample test set, used once
per selected run.

**Shared model for all SNN arms.** One recurrent layer of 128 ALIF neurons, dt = 10 ms,
τ_m = 20 ms, adaptation τ_a = 200 ms, β = 1.8 (threshold A = 1 + β·a,
a ← ρa + (1−ρ)z), reset by subtraction, no self-connections, pseudo-derivative
ψ = 0.3·max(0, 1 − |v − A|). Leaky readout y_t = κ y_{t−1} + W_out z_t (τ_out = 30 ms),
logits y_t + b. Loss: cross-entropy at **every** time step, averaged. Prediction:
argmax of Σ_t softmax(logits_t). Input weights N(0, 3/√700), recurrent N(0, 0.5/√128).
Trainable parameters: 105,856 hidden (W_in 89,600 + W_rec 16,256) + 2,580 readout =
108,436.

**Arms.**

| arm | what learns | how |
|---|---|---|
| (a) `gru` | all | GRU(700→48) + linear readout per step, same per-step loss, BPTT + Adam. 108,980 params (matched). |
| (b) `bptt` | all | ALIF SNN, surrogate-gradient BPTT (autograd), Adam. Reset path detached. |
| (c) `eprop_kp` | all | ALIF SNN, online e-prop: per-synapse eligibility traces (membrane + adaptation, κ-filtered) × learning signal L_t = B·(π_t − y*). B is learned with Kolen–Pollack: B receives exactly the update Adam applies to W_outᵀ, and both decay by 1e−3 per step, so B − W_outᵀ shrinks geometrically. |
| (d) `eprop_rf` | all | as (c), B fixed random (feedback-alignment control). |
| (e) `reservoir` | readout only | the same ALIF SNN frozen at initialization; readout trained with Adam (exact gradient). |
| `eprop_sym` (supplementary) | all | as (c) with B = W_outᵀ exactly; isolates the cost of e-prop's truncation from the cost of the feedback pathway. |

E-prop is implemented without autograd, forward in time only; gradients are
accumulated over a minibatch of 32 and applied with Adam (online in time, not
per-sample online). The implementation is verified to equal BPTT **exactly**
(max abs difference 1e−17, float64) when BPTT detaches only the recurrent-input path,
which is the single term e-prop truncates (`experiments/team_shd/test_eprop_exact.py`);
with full BPTT the cosine between the two gradients was 0.994 on the test network.

**Budget and selection.** Minibatch 32, 12 epochs for every arm (equal data passes),
Adam. Seed-0 learning-rate grid: GRU {1e−3, 3e−3, 1e−2}; BPTT {1e−3, 3e−3}; reservoir
{3e−3, 1e−2}; e-prop KP {1e−3, 3e−3}. The e-prop random-feedback control reuses the
lr selected for KP so it differs only in the feedback matrix. The checkpoint with
the best validation accuracy across epochs is kept; that checkpoint alone is
evaluated on test. Seeds 1 and 2 rerun the selected configuration. Supplementary
(not part of the decision): GRU and BPTT seed 0 at 40 epochs; `eprop_sym` seed 0.

**Measurements.** Test accuracy (mean ± sample s.d. over seeds 0–2). Synaptic events
per test sample for SNNs = input spikes × 128 fan-out + hidden spikes × (127 recurrent +
20 readout); for the GRU, dense multiply-accumulates per sample. Training memory per
sample: for BPTT arms the bytes of distinct tensors autograd saves during a forward pass
over 100 steps (measured with `saved_tensors_hooks`); for e-prop the bytes of the traces
it carries (presynaptic trace, per-synapse adaptation eligibility and κ-filtered
eligibility, neuron and readout state). Shared accumulated gradients and parameters
are excluded from both, as they do not scale with batch.

**Decision rule (predeclared).** Pass: e-prop-KP test mean within 3 points of the GRU
at substantially lower training memory (interpreted as < 0.5× the GRU's per-sample
training memory). Kill: e-prop-KP more than 8 points below the BPTT SNN **and** below
the GRU.

## Status: incomplete

Some planned runs are missing. The machine kept dropping into sleep ("Dark Wake Thermal
Emergency" in `pmset -g log`, roughly 40 s of compute every 15 min from about 19:18), so
each e-prop run (about 17 min of compute) could not finish within the budget.

| run | status |
|---|---|
| seed-0 learning-rate grids, all four arms | done |
| `gru`, `bptt`, `reservoir` seeds 0–2 | done |
| `eprop_kp` seeds 0, 1 | done |
| `eprop_kp` seed 2 | **unfinished** (reached epoch 8 of 12, val 0.293 at that epoch) |
| `eprop_rf` seeds 0–2 (arm d) | **not run** |
| supplementary: `eprop_sym`, `gru`/`bptt` at 40 epochs | **not run** |

`experiments/team_shd/run_all.py` is left running in the background. It skips finished
runs, so `python experiments/team_shd/aggregate.py` will refresh the JSON once it is done.
Everything below uses only the finished runs.

## Results (official SHD test, best-val checkpoint, 12 epochs)

| arm | lr (val-selected) | seeds | val acc, seed 0 | test acc mean ± s.d. | per-seed test | trainable params | training memory / sample | inference cost / test sample |
|---|---|---|---|---|---|---|---|---|
| (a) GRU, BPTT | 1e-3 | 0,1,2 | 0.599 | **73.6 ± 1.5** | 73.5, 75.1, 72.2 | 108,980 | 434.6 kB | 10.87M dense MACs |
| (b) ALIF SNN, BPTT | 1e-3 | 0,1,2 | 0.508 | **53.1 ± 0.6** | 52.4, 53.4, 53.4 | 108,436 | 460.4 kB | 1.36M syn. events (rate 0.162) |
| (c) ALIF e-prop, KP | 1e-3 | 0,1 | 0.464 | **55.1 ± 2.1** (n=2) | 53.7, 56.6 | 108,436 | 853.8 kB | 1.46M syn. events (rate 0.214) |
| (d) ALIF e-prop, random B | — | — | — | not run | — | 108,436 | 853.8 kB | — |
| (e) reservoir + readout | 1e-2 | 0,1,2 | 0.222 | **26.7 ± 2.8** | 24.3, 29.7, 26.1 | 2,580 | 6.0 kB | 1.24M syn. events (rate 0.097) |

Chance is 5%. The seed-0 grids, with val accuracy as the selection criterion:
GRU 1e-3 0.599 / 3e-3 0.560 / 1e-2 0.486; BPTT 1e-3 0.508 / 3e-3 0.439;
e-prop KP 1e-3 0.464 / 3e-3 0.462; reservoir 3e-3 0.212 / 1e-2 0.222. The
speaker-disjoint val split is harder than test, and its ranking is noisy: GRU val
s.d. is 5.6 points across seeds, against 1.5 on test.

In e-prop KP, the cosine between B and W_outᵀ rose from 0.18 after epoch 1 to
0.995 by epoch 12 on both seeds, so the learned feedback did align with the readout.

**Training memory against sequence length**
(`docs/experiments/results/team_shd_memory_scaling.json`, bytes per sample):

| T (steps) | BPTT SNN | GRU | e-prop (ALIF, κ-filtered) |
|---|---|---|---|
| 50 | 244k | 218k | 854k |
| 100 | 460k | 435k | 854k |
| 200 | 894k | 868k | 854k |
| 400 | 1.76M | 1.74M | 854k |

E-prop memory does not depend on T but is dominated by its two per-synapse traces
(2 × 128 × 828 floats). At T = 100 it is **1.96× the GRU** and 1.85× the BPTT SNN. It
only breaks even at about T ≈ 200. A plain LIF without adaptation and without readout
filtering would need only about 6.5 kB per sample, because its eligibility factorises.
That variant was not run.

## Decision against the predeclared rule

* **Pass: not met, on both conditions.** E-prop KP is 18.5 points below the GRU
  (55.1 vs 73.6), and at T = 100 its training memory is higher than the GRU's (1.96×),
  not below 0.5×.
* **Kill: not triggered.** E-prop KP is 2.1 points *above* the BPTT SNN, not 8 below.
  This holds with n = 2, and seed 2 might lower the mean. For the kill to fire, seed 2
  would need a test accuracy below about 0.48 (mean below 45.1). Seeds 0 and 1 scored
  53.7 and 56.6.
* **Arm (d) is missing.** So this experiment cannot say whether Kolen–Pollack feedback
  beats random feedback.

## Interpretation

1. **Local learning is not the bottleneck here; the spiking model is.** Online e-prop
   with learned feedback matched surrogate-gradient BPTT on the same ALIF network
   (55.1 vs 53.1). Both are about 19–20 points below a parameter-matched GRU under the
   same 12-epoch, per-step-loss budget. The gap to close is SNN vs GRU, not e-prop vs BPTT.
2. **These SNN numbers are below the published SHD range** (BPTT ALIF SNNs typically
   reach 80–90%). Likely causes: one 128-unit layer, no input-weight or τ tuning, only
   12 epochs, and a 1 s window. The 40-epoch ceiling runs that would show how much is
   budget were not completed, so treat the absolute SNN accuracies as a lower bound for
   this architecture.
3. **The memory claim for e-prop does not hold for ALIF at T = 100.** Per-synapse
   adaptation and filtered eligibility traces cost more than storing 100 steps of
   activations. E-prop's memory advantage only appears for long sequences or with
   factorised (non-adaptive LIF) traces.
4. **The reservoir floor (26.7%) is far below every trained arm.** Training the
   recurrent weights matters on SHD; a fixed random SNN plus a linear readout is not
   enough.

## Reproduce

```
python experiments/team_shd/prep_shd.py data_shd            # bin h5 -> npz
python experiments/team_shd/test_eprop_exact.py             # e-prop == truncated BPTT (1e-17)
python experiments/team_shd/run_all.py                      # sequential, resumable
python experiments/team_shd/memory_scaling.py
python experiments/team_shd/aggregate.py                    # -> docs/experiments/results/team_shd_{runs,summary}.json
```

