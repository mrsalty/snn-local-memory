# M3 validation record

M3 implements the pre-registered experiment 001 protocol: the fixed anonymous
feature encoder, pattern/cue construction, numeric stimuli, training/recall
orchestration, the paired control arms, the external decoder/metrics and small
plots. It does not by itself produce a memory result; a negative outcome is a
valid result.

## Implemented contract

`encoding.py` builds a seeded equal-size partition of the 320 excitatory cells
into 16 disjoint feature populations and supplies the 4×4-grid patterns and all
48 unique two-feature cues. `experiment.py` carries the versioned
`ExperimentConfig` matching the fixed table in
`docs/experiments/001_associative_memory.md`; it owns the presentation/order
generation, the checkerboard association scramble, Poisson external input, the
four training arms (fixed, Hebbian, STDP, scrambled-schedule) and the seven
retrieval arms (no-update, Hebbian, STDP, scrambled, shuffled E→E weights,
no-recurrence, recurrence-cut), plus the empty-cue control. `evaluation.py`
computes population rates and the uncued-only recovery/FP-rate/precision/F1/
exact/selectivity metrics solely from recorded spikes; it never enters the
simulator. `plotting.py` renders a representative raster and per-feature
population-rate traces with the cue boundary.

Retrieval always resets fast state and freezes plasticity, and the code checks
after the fact that learned weights were unchanged during recall. Training resets
all fast state between presentations and preserves only weights. Ground truth
never reaches the network; the decoder reads recordings afterward. The per-seed
generator map follows the protocol offsets 10·r + {0..6} for topology, encoding,
training order, training input, retrieval input, association scramble and weight
permutation; the protocol's +7 bootstrap slot is reserved for the cross-seed
decision analysis.

## Verification

Run from the repository root:

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m pip check
```

The M3 additions verify that the encoding is a complete disjoint partition, the
grid patterns balance features and the cues are unique, the scramble preserves
row/column marginals, training schedules pair stimulus seeds and keep marginals,
reconstruction metrics score only uncued features on hand-constructed
predictions, Poisson stimuli are seeded and target only the cued population, the
50 ms-window instability rate isolates the hottest window, and `decision.py`
produces correct paired differences, deterministic percentile bootstrap bounds
and faithful H1/H2 decisions on synthetic summaries. On 2026-09-18 the complete
suite passed: **104 tests in 1.1 s** (the 86 earlier M0–M2 tests plus 18 M3
tests). Ruff lint, formatting and `pip check` also passed.

An end-to-end smoke run (`python -m snn.experiment --smoke`, one epoch, one
retrieval realization, 20 scramble proposals) completed and saved
`seed-100-summary.json` and `seed-100-artifacts.pt` with finite,
correctly-structured summaries for every arm and the empty-cue control, and the
representative retrieval plot was generated. As expected for a single-epoch
mechanics check, it shows no learned recall (recovery 0.0 in every arm) and low
activity: about 7.3 Hz mean E rate during training, about 1.7 Hz during
retrieval, no inhibitory firing, no E→E weight saturation, and a silent empty-cue
control confirming reset integrity.

M3 also includes `decision.py`, which consumes the saved per-seed summaries and
evaluates the pre-registered H1/H2 decision criteria: the recovery/FPR cutoffs,
the F1 margins against the four primary controls, the paired percentile bootstrap
intervals (98.75% per difference for H1, 95% for H2), and the 50 ms-window
high-activity instability gate. It is unit-tested on synthetic summaries and
runnable later via `python -m snn.decision <directory>`.

These checks establish that the protocol is implemented faithfully and runs end
to end. They do not establish a memory result. The full evaluation — the 20 root
seeds 100–119 with five retrieval realizations per cue and the Δt = 0.5 ms
replication, followed by the decision criteria in `decision.py` — is the runnable
next step and is not claimed here.