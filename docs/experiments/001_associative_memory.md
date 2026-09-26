# Experiment 001 — partial-cue association retrieval

Status: **full 20-seed evaluation executed; negative result recorded**. Version 0
is a declared starting experiment, not a report of successful memory; a failed
hypothesis is useful. The trained Hebbian arm saturated (see
[002](002_homeostatic_scaling.md) for the diagnosis and follow-up). The harness,
encoder, metrics, controls and decision criteria are in `src/snn/` (including
`decision.py`).

## Question and hypotheses

Can repeated co-activation produce synaptic changes that selectively recruit
withheld features from a unique partial cue after all fast state is reset?

Primary hypothesis H1: the specified bounded symmetric Hebbian rule improves
missing-feature recovery over matched nonlearning and association-null controls,
with low distractor activation during a late cue window. H0: no such selective
improvement. STDP is a prespecified secondary comparison, not a fallback chosen
after seeing the primary result. H2, also secondary: selective completion continues
after removing all input and waiting through a guard interval.

Success supports associations among imposed codes. It does not demonstrate learned
representations, semantics, indefinite retention, or an attractor theorem.

## Setup and fixed reference parameters

| Quantity | Reference value |
| --- | --- |
| Neurons | 320 E + 80 I, CPU float64 |
| Incoming edges per neuron | 40 from E, 10 from I; no self/duplicate edges |
| Initial weights | E→E +0.5, E→I +2, I→any −4 mV |
| Plastic edges / bounds | E→E only / [0,8] mV |
| Membrane | τ_m 20 ms; rest/reset −65 mV; threshold −50 mV |
| Timing | Δt 1 ms; refractory 2 ms; fixed synaptic delay 1 ms |
| Synaptic filter | τ_s 5 ms, held-drive schedule in theory.md |
| Feature populations | 16 disjoint E populations, 20 neurons each |
| Patterns | Eight patterns, four features each |
| Training | 20 epochs × 8 presentations; each 200 ms drive + 100 ms blank |
| Local traces | Both 20 ms; all-pairs, no zero-lag pairs |
| Update sizes | Hebbian 0.01; STDP +0.01/−0.0105 mV per weighted pair |
| Input | Independent Poisson events, 100 Hz per stimulated E cell |
| External event area | q = 250 mV·ms; bin drive q × count / Δt |
| Background input | Zero; I cells receive no external stimulus |
| Retrieval | 100 ms cue + 200 ms without external drive |
| Main activity threshold | Population mean rate ≥ 5 Hz |

External counts per bin are Poisson(100 × Δt / 1000), not a shared spike train
for the population. Input is identical in distribution during training and cueing.
It is resistance-scaled drive, not direct assignment of output spikes. The full
stimulus trains are generated in the harness and paired across rule conditions.

These settings may yield silence, nonselective bursts or saturation. Do not silently
alter them. M1/M2 pilots can check mechanics, stimulus-evoked activity and finite
values on development seeds 0–4. If a parameter is changed, version this table and
explain why before running evaluation. Do not choose settings using reconstruction
scores, target-specific gains or final evaluation seeds. Later exploratory tuning
must be reported separately with all tried settings and a new held-out seed set.

## Pattern construction and cues

Arrange feature IDs 0–15 in a row-major 4×4 grid. The four rows and four columns
are the training patterns. Every feature occurs exactly twice; different patterns
share at most one feature. Randomly permute the 320 E neuron IDs using the encoder
seed and partition them into 16 blocks of 20. This assignment is fixed for the run.
Population overlap is zero even though patterns share features.

Primary retrieval tests all six two-feature subsets of every pattern (48 cues).
Each uniquely identifies a trained pattern and withholds two features. Secondary
tests use all four three-feature subsets (32 cues, one withheld feature). Full
patterns (8) are input-response checks, not recovery successes. A one-feature cue
is ambiguous between a row and column and is excluded from unique-completion claims.
An empty cue is tested as a false-activation control, not scored for recall.

The active fraction of the E population under full input is 25%; this is not an
ultrasparse code. Sparse graph connectivity and sparse population coding are
different properties. Code sparsity and interference are M4 variables.

## Replication and experimental variables

Evaluation root seeds are 100–119 (20 independent network/encoder runs), with five
independent retrieval stimulus realizations per cue. Average these trials and
patterns within each seed first; do not treat neurons or the 240 primary trials
per seed as independent replicates.

Use separate local CPU generators with explicit saved seeds. For root r, use
10r+0 for topology, +1 for encoder, +2 for training order, +3 for training input,
+4 for retrieval input, +5 for association scrambling, +6 for weight permutation
and +7 for bootstrap resampling. Persist realized tensors to avoid dependence on
call order. Reinitialize generators or replay inputs across paired arms.

Manipulated variables are learning rule, control condition, and cue size; only
the Hebbian two-feature-cue late-window comparison is primary. All other values
are fixed. A half-timestep replication is a numerical sensitivity check with
unchanged physical parameters, not another learning algorithm.

## Training procedure

1. Create one random graph and feature partition per root seed. Clone initial
   weights for fixed, Hebbian and STDP arms. Save all initial state/configuration.
2. For each epoch, shuffle the order of the eight patterns using the dedicated
   order generator. Use the same presentation order and external counts across arms.
3. Before each presentation reset voltage, refractory counters, delayed spikes,
   synaptic drive and learning traces. Preserve weights only.
4. Present the full pattern for 200 ms, then no external drive for 100 ms. The
   selected local rule stays enabled throughout these 300 ms; tail activity may
   learn. At the next presentation reset all fast state again.
5. Record E/I firing rates, weight quantiles, fraction of E→E weights at bounds
   and finite-state diagnostics. Save final weights. No expected response, identity
   label, similarity score or reconstruction error is supplied to the network.

The artificial resets prevent associations between adjacent trials. This protocol
does not yet test continuous-stream learning, and the blank interval alone is
not relied on to remove activity.

## Retrieval procedure and windows

For every cue, independently reset all fast state, load the same trained weights
and freeze plasticity. Never recall immediately from a training state. Present
the cue populations for 100 ms, then set all external drive to zero until 300 ms.

Spike timestamps use right-closed windows to match endpoint recording:

| Window | Interval | Interpretation |
| --- | --- | --- |
| Onset | (0,50] ms | Transient diagnostic only |
| Primary | (50,100] ms | Late cue-driven completion |
| Guard | (100,200] ms | Excluded from autonomous success |
| Secondary | (200,300] ms | Post-cue completion |

The guard is five membrane and twenty synaptic time constants with these defaults.
It reduces passive residues but cannot alone prove recurrence is responsible.
No washout resets occur during a recall trajectory. Even after guard, selective
activity is evidence for the finite window, not indefinite persistence.

## Required controls

| Control | Construction | What it tests |
| --- | --- | --- |
| No-update exposure | Same graph, initial weights, inputs and presentation count; learning disabled throughout | Whether synaptic learning changes retrieval; after reset this equals an untrained network |
| Scrambled co-occurrence | For each epoch, randomize the binary 8×16 presentation matrix while preserving row sum 4 and column sum 2 | Whether true associations, rather than marginal exposure, matter |
| Shuffled learned weights | Independently permute learned E→E weights among E sources incoming to each E target, preserving each target's multiset and all other edges | Specific weight placement versus increased recurrent gain |
| No recurrence | Set propagated recurrent input to zero throughout recall; identical numeric cue | Whether external input alone accounts for responses |
| Recurrence cut at offset | Clone actual state at 100 ms; suppress every subsequent recurrent arrival while allowing existing drive to decay | Whether autonomous-window activity exceeds residual voltage/filter effects |
| Empty cue | Trained weights, fully reset fast state, zero input for 300 ms | Spontaneous/nonselective activity and reset integrity |

For the scrambling algorithm, start from the original incidence matrix each epoch.
Perform 10,000 proposals: choose two distinct rows and columns uniformly; swap
the diagonal and off-diagonal entries only for a 2×2 checkerboard of 0/1 values.
Record accepted swaps and realized pair co-occurrence counts. This is a specified
finite mixing procedure, not a claim of independent uniform matrix samples.
Chance retention of some original pairs is expected; do not reject samples based
on scores. Independently permute row order afterward. Train the same local rule
on this control stream and evaluate against the original patterns. No semantic
feature relabeling or order-only shuffling is substituted for this null.

Use one weight permutation per seed, fixed for all cues, and record it. It may
leave some equal weights unchanged. All controls use paired retrieval inputs.
Replicate the learned-rule controls for STDP but interpret those as secondary.
Disabling plasticity during retrieval is mandatory for *every* arm and is not
itself a separate null condition.

## Decoder and metrics

For population f of size n_f and window length T_ms, define
r_f = 1000 × spike_count_f / (n_f T_ms) Hz. Predict f active iff r_f ≥ 5 Hz.
Use that same threshold for all features, seeds, arms and both evaluation windows.
No top-k decoder, pattern lookup, forced four-feature output or training feedback.

Let P be the target feature set, C the cue, U = P minus C, and D = all features
minus P. Score predictions on features outside C first:

- Missing-feature recovery: TP_U / |U|.
- Distractor false-positive rate: FP_D / |D| (12 distractors per pattern).
- Uncued precision: TP_U / (TP_U + FP_D); define as 0 if no predictions.
- Uncued F1: 2TP_U / (2TP_U + FP_D + FN_U).
- Exact uncued completion: every U active and every D inactive.
- Full-pattern exact match and macro balanced accuracy are secondary; raw overall
  accuracy is never the headline because negatives and cued cells dominate it.
- Continuous selectivity: mean rate on U minus mean rate on D; also save all
  16 rates to expose threshold effects.

For full cues U is empty: report activity and false positives; mark recovery/F1
as not applicable. For empty cues report all-feature activation and firing rates.
For silence, recall/precision/F1 are 0 and FPR is 0; silence cannot pass H1.

Also report mean E/I rates, fraction of cells spiking, active-feature count, weight
saturation, and population-rate trajectories in nonoverlapping 10 ms bins.
Define secondary completion latency as the end of the first of three consecutive
20 ms bins with all U and no D active at the same 5 Hz threshold; report no such
run as censored at 300 ms. This is a sustained decoding criterion, not mathematical
convergence. Do not impose stationary dynamics on a spiking network.

Report threshold sensitivity at 2 and 10 Hz alongside the fixed 5 Hz analysis.
Do not replace the primary threshold based on which result looks best.

## Decision criteria and uncertainty

The following operational cutoffs are chosen before measurement, not derived
biological constants. Report continuous results even when cutoffs are missed.

For H1, on the primary window and two-feature cues require all of:

1. Mean seed-level missing-feature recovery ≥ 0.5 and mean distractor FPR ≤ 0.1.
2. Mean seed-level uncued F1 exceeds each of no-update exposure, scrambled
   co-occurrence, shuffled weights and no-recurrence by at least 0.1.
3. For each of those four paired differences, the lower bound of a two-sided
   98.75% percentile bootstrap interval is above 0. Resample 20 paired seed units
   with replacement 10,000 times, using generator seed 1007. These four intervals
   use a Bonferroni family-wise 5% allocation; bootstrap coverage is approximate.
4. No non-finite or high-activity instability in the primary trained arm.

Report ordinary 95% seed-bootstrap intervals for descriptive metrics and every
seed's result. These thresholds define evidence for this finite protocol, not a
universal proof. No post-hoc seed exclusions or seed-count extensions to obtain a
positive decision. Weak or wide intervals mean insufficient evidence.

Evaluate H2 using the same recovery/FPR cutoffs in the secondary window, and
report paired differences from the recurrence-cut control. H2 is supported only
if its mean F1 improvement is at least 0.1 with a positive lower 95% paired
bootstrap bound; treat this and STDP results as exploratory secondary evidence,
not a substitute for H1. A positive H1 with failed H2 means cue-dependent access.

High-activity instability is defined as mean E rate > 100 Hz in any full 50 ms
window during a training or recall trial. Record such runs; do not tune their
inhibition away or discard them. Non-finite state aborts that run and is reported
as a numerical failure; do not compute a favorable complete-case mean. Any missing
evaluation run blocks a success declaration pending an explained rerun/fix.

## Failure modes and interpretation

Silence can indicate insufficient recurrent gain, excessive inhibition or absent
learning. Global activation can indicate nonspecific Hebbian saturation. Cue-only
responses refute completion at the chosen settings; post-cue silence alone does
not refute H1. STDP may encode incidental ordering or depress co-occurrences.
Sparse directed wiring may fail to support return paths or sufficiently convergent
input. Results sensitive to Δt or simultaneous-spike conventions are numerically
fragile. Inspect controls and rate/weight traces to distinguish these possibilities.

Failure of the cutoffs is a negative result for the specified model/protocol.
It does not refute all local-learning networks. Do not add target-dependent
currents, label-aware weights, decoder tuning or hidden reward signals to rescue it.

## Artifacts and follow-up

Save config, source revision (and dirty diff if relevant), package versions,
platform/dtype, seed map, topology, feature assignments, stimuli, final weights,
per-trial rates/metrics, failure flags and representative raw spikes. Unit tests
must verify reset isolation, frozen recall weights, scramble marginals, cue
uniqueness and metric values on hand-constructed predictions before running M3.

M3 plots: raster and population trajectories with cue/guard/measurement boundaries,
initial/final E→E histograms and per-seed control comparisons. No dashboard.
Repeat the frozen configuration with Δt = 0.5 ms using the same underlying external
event times, physical delay and refractory time; report metric changes, without
choosing the discretization with better recall.

M4 studies ambiguous cues, added distractors, overlapping populations, lower code
density, load, interference, forgetting and continuous exposure. If considering
covariance learning, homeostasis or normalization, introduce one mechanism per
version with an ablation and explicit locality definition. GPU scaling remains M5.
