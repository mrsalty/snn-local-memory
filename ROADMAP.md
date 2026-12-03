# Roadmap and gates

Current priority (3 December 2026): the main benchmark is CIFAR-10. The goal is learning without
backprop, so backprop networks are reference ceilings only. The gates, in order, are:

1. **Run random-feedback (DFA) and shuffled-label controls for the layer-local Kolen–Pollack ladder**,
   D=1–4, seeds 0–2. Together with a properly trained same-architecture backprop reference, these
   decide whether the ~3-point gap to a standard CNN comes from the learning rule or the architecture.
2. **Deeper local network.** VGG-style 6–8 layers with augmentation, compared with a CNN of the
   same shape trained to convergence. The target is the ~92% backprop-free CIFAR-10 result of
   Nøkland & Eidnes (2019), in a spiking local network.
3. **Self-supervised and hybrid local objectives** on the same architecture, compared with
   label-efficiency curves at 1%, 10% and 100% of labels.
4. **SHD at published strength** (two-layer adaptive-LIF with delays), trained by BPTT and then by
   e-prop with learned feedback.

Full record, artifacts and open items: [team-run handoff](docs/handoff/2026-12-03_team_run/HANDOFF.md).
The earlier history follows.

The research objective is local emergence of persistent representations and
memories. V0 only tests associations among fixed supplied representations.
No milestone depends on producing a positive memory result.

| Milestone | Scope | Gate |
| --- | --- | --- |
| M0 — implemented | LIF state and constant-drive stepping; explicit units, spikes/reset/refractory behavior; analytical tests and optional mechanics plot | Unit tests, numerical reference checks and package checks pass |
| M1 — implemented | Fixed sparse E/I topology, delayed synaptic drive and recurrent stepping | Hand-calculated propagation/delay tests, sign/degree/duplicate invariants, deterministic topology and timestep checks pass |
| M2 — implemented | Fixed, bounded symmetric Hebbian and pair STDP rules | Isolated causal/anti-causal/zero-lag tests, clipping, locality, freeze and reproducibility checks pass |
| M3 — implemented | Versioned experiment 001, static features, independent evaluator, paired controls and saved artifacts | Protocol implemented faithfully; seed-level report, nulls and negative results retained |
| M4 — deferred | Robustness, interference, capacity, forgetting, code overlap and continuous exposure | Change one factor at a time; distinguish exploratory from held-out confirmation |
| M5 — deferred | Profile useful workloads; evaluate GPU execution | CPU/GPU numerical and scientific agreement; measured scaling justifies added complexity |

**M3 is implemented.** The V0 design is documented through M3; the experiment
protocol, fixed encoder, evaluation metrics, controlled runs, recorder and
cross-seed decision criteria are in `src/snn/`. No further module stubs are
required. Unsuccessful associative retrieval is a valid M3 outcome. What remains
before moving to M4/M5 is to run the full 20-seed evaluation (root seeds
100–119) and the Δt = 0.5 ms replication, then apply the decision criteria in
`src/snn/decision.py`, as recorded in
[docs/m3-validation.md](docs/m3-validation.md). Representation learning requires
a separately designed later experiment; it is not implied by successful
completion of the experiment with the fixed encoder.

## Experiment 001 result and v2

The full 20-seed evaluation (root seeds 100–119) was run and returned a negative
result: the symmetric Hebbian arm saturated its E→E weights to the 8 mV upper
bound, producing global activation (FPR 1.0, mean E ≈ 291 Hz, `stable = false`).
A failed hypothesis is useful; the result is recorded in
[docs/experiments/001_associative_memory.md](docs/experiments/001_associative_memory.md).

Experiment 002 (implemented) adds one strictly local homeostatic mechanism —
postsynaptic synaptic scaling (Turrigiano) — plus a parallel seed driver and a
Δt-threading fix, documented in
[docs/experiments/002_homeostatic_scaling.md](docs/experiments/002_homeostatic_scaling.md).
The v2 reference run (seeds 100–119) and a development-seed budget sweep were
executed: scaling removes the saturation, but symmetric positive-only Hebbian
yields no selective completion at any budget (recovery 0, active pinned at 2;
the 160 mV budget is training-unstable). The next levers are an oracle-weight
topology-expressiveness probe and a depressive/competitive rule (covariance/BCM
or weight-dependent STDP). Wiring the v2 decision criteria into
`src/snn/decision.py` remains a follow-up; M4/M5 stay deferred.

The exploratory [oracle-weight probe](docs/experiments/003_oracle_weight_probe.md)
has now run on development seeds 0–2. Manually assigned pattern connections
support stable partial completion at 6 mV (38% recovery, no false positives),
and nearly complete recall at 7 mV (98% recovery, 8.5% false positives), though
one cue at 7 mV exceeds the activity stability limit. Shuffling the weights
removes recall. This establishes some capacity for selective completion in the
existing wiring, not successful learning or a fully stable solution. The next
learning experiment remains a depressive/competitive rule with an ablation.

Experiment 004 implemented a local covariance rule with slow endpoint activity
averages. Its seed-0 development screen found no selective-completion setting:
0.01–0.06 mV left recall silent, while 0.10 mV caused global activation. The
negative screen is recorded in
[docs/experiments/004_covariance_learning.md](docs/experiments/004_covariance_learning.md).

The [literature options review](docs/literature/associative_memory_options.md)
compares published candidates. It recommends reproducing BCPNN as a separate
end-to-end reference, then testing competitive STDP and weight-dependent STDP
individually in the current graph. No paper located supplies a drop-in rule
validated on the exact experiment used here.

Experiment 005 added a local selective-inhibition circuit (E→E strengthen,
co-active E→I strengthen, co-active I→E release). The corrected five-epoch seed-0
pilot confirms both directions learn (E→I 8.0→8.62 mV, I→E −4.0→−3.50 mV), but
retrieval remains silent at the feature threshold and the scrambled control
changes nearly identically. It is a valid mechanics result only, recorded in
[docs/experiments/005_selective_inhibition.md](docs/experiments/005_selective_inhibition.md).

Experiment 006 implements the BCPNN rate baseline the review recommended as a
separate reference. A compact log-ratio association rule learns marginal and
joint feature probabilities from the full patterns and derives the effective
weight `log(p_ij / (p_i p_j))` — positive for co-occurring features, negative
for anti-correlated ones — then iterates recall from two-feature cues. It
recovers all 48 cues exactly (`exact_completion = 1.0`), with a same-assembly
weight of ln 2 ≈ 0.69 and an anti-correlated weight of ≈ −11.0. This validates
only the BCPNN association calculation on the grid task, not LIF dynamics,
Poisson spiking, modular competition or any spiking architecture. Recorded in
[docs/experiments/006_bcpnn_rate_baseline.md](docs/experiments/006_bcpnn_rate_baseline.md).

The open next step is carrying BCPNN's *signed* couplings into the spiking
graph: negative effective associations cannot be copied onto the positive-only
E→E synapses and must be mediated through an inhibitory motif, which the random
graph does not currently provide as structure. This is written up before any
code in [docs/spiking-bcpnn-design.md](docs/spiking-bcpnn-design.md).

Experiment 007 implements that design note's first, architecture-track step as a
self-contained model, separate from the LIF circuit: `src/snn/bcpnn_spiking.py`
adds stochastic Poisson spiking and modular soft winner-take-all competition to
the BCPNN log-ratio rule, with modules fixed to the four mutually exclusive grid
diagonals. On the eight grid patterns it reproduces the rate baseline's weights
(same-assembly `ln 2 ≈ 0.69`, anti-correlated `≈ −11.0`) and completes all 48
two-feature cues both during the cue and after the cue is released (post-cue
persistence 48/48). This validates the modular spiking architecture on the grid
task only: it is not a reproduction of the published BCPNNSim, it has no hidden
representations or structural rewiring, and it does not touch the LIF graph.
Recorded in
[docs/experiments/007_bcpnn_spiking.md](docs/experiments/007_bcpnn_spiking.md);
the rule-level bridge (design-note steps 2–3) remains open.

Experiment 008 freezes a capacity protocol for the spiking BCPNN and pilots two
rule-level levers on development seeds, then confirms the frozen setting on fresh
seeds 300–319. The primary metric is exact completion on unambiguous two-feature
cues (pairs stored exactly once), which removes the task-ambiguity confound.
Scaling the negative effective weights (`negative_gain = 4`) raises exact
completion from 0.418 to 0.532 at 16 patterns, 0.192 to 0.294 at 32 and 0.059 to
0.171 at 64 on the confirmation seeds, while flooring rarely co-occurring pairs
backfires because a legitimate association is itself rare in this regime. The
negative coupling is therefore the binding constraint, but the lever does not
remove the limit: exact completion stays below 0.53 for 16 or more stored
patterns, because the model has one unit per feature per module and cannot
separate patterns that share a feature. Removing that limit needs the modular
hidden population of the published system, which is a representation-learning
change the project defers. Recorded in
[docs/experiments/008_bcpnn_capacity.md](docs/experiments/008_bcpnn_capacity.md).

Experiment 009 implements the change 008 identified as necessary: a modular hidden
population (`src/snn/bcpnn_hidden.py`) with `hidden_per_module` competing units per
module and an online Bayesian-Hebbian input→hidden code, measured on the same
frozen protocol. On fresh seeds 300–319 it removes the capacity ceiling at high
load — exact completion on unambiguous cues rises from 0.068 to 0.980 at 64 stored
patterns and from 0.190 to 0.979 at 32 (H=64) — and the gain scales with the hidden
population size. It is not a strict improvement: for 4–8 patterns the feature-unit
baseline of 007 still wins, because the online code needs enough stored patterns to
separate and the read-out is forced to name one feature per module. Prototyping
also showed the code collapses onto one winner per module for small H through the
standard BCPNN bias term, which is why the benefit appears only at H ≥ 16 and
argues for a homeostatic sparsity mechanism. Recorded in
[docs/experiments/009_bcpnn_hidden.md](docs/experiments/009_bcpnn_hidden.md).

Experiment 010 tests whether 009's capacity gain was an artifact of its module
partition, by making the partition injectable. The diagonal choice is not special:
a fixed random cover performs the same on matched data (0.67–0.80 versus
0.73–0.76). The blocker is instead the "one active feature per module" code shape —
on arbitrary 4-subsets only 10–17% of patterns are representable by the forced code
and exact completion collapses to 0.09–0.12 for both partitions. So 009 is a
matched-assumption result, and the change required before any real-task work is a
sparse multi-winner code with a general reconstruction read-out, not a different
partition. Recorded in
[docs/experiments/010_bcpnn_partition.md](docs/experiments/010_bcpnn_partition.md).

Experiment 011 implements that prerequisite. Replacing the per-module
winner-take-all with a sparse multi-winner code (independent units held at a target
sparsity by a local homeostatic threshold) and a general read-out removes the
task-shaping blocker. On arbitrary 4-subsets, confirmed on fresh seeds 300–319,
exact completion on the withheld features is 0.778/0.810/0.767 at 16/32/64 stored
patterns, against 0.116/0.100/0.012 for the forced one-winner model and
0.031/0.004/0.000 for the feature-unit baseline. This is the first BCPNN variant in
the project measured on data matched to nothing, it is more stable across store
size than either earlier model, and it exceeds experiment 007's matched-data
results (0.475/0.200/0.056). Recorded in
[docs/experiments/011_bcpnn_sparse.md](docs/experiments/011_bcpnn_sparse.md).

Experiment 012 screens the parameters that 011 inherited from prototyping (one
factor at a time, development seeds) and freezes a reproducible baseline. Only
`n_hidden` moved: 32/64/128/256 give pooled exact completion 0.543/0.780/0.896/0.946,
while `sparsity=0.04`, `alpha=0.01` and `beta=0.01` were confirmed as the optima.
The homeostatic rate is the delicate one — `beta=0.002` collapses to 0.183 because
the code is no longer held sparse. The frozen setting (`n_hidden=256`) confirms on
fresh seeds 400–419 at pooled 0.942 against 0.720 for the 011 default, and is the
baseline future work must beat. Recorded in
[docs/experiments/012_bcpnn_sparse_screen.md](docs/experiments/012_bcpnn_sparse_screen.md).

Experiment 013 removes the last task-shaped assumption in the model: the supplied
pattern cardinality `readout_k`. A cardinality-free threshold read-out, frozen at
`readout_threshold = -1.0` (the point where its mean set size equals the true
withheld-feature count), scores 0.868 on fresh seeds 500–519 against 0.950 for the
rank read-out — a measured cost of 0.082 for dropping `k`. The read-out
under-activates at recall (1.75 features where 2 are withheld) because the cue
drives less hidden activity than a full pattern, which is what the negative
threshold repairs. Part of the residual gap is the all-or-nothing metric rewarding
a fixed output cardinality. Recorded in
[docs/experiments/013_k_free_readout.md](docs/experiments/013_k_free_readout.md).

Experiment 014 separates the two error types that exact-set scoring hides.
`src/snn/bcpnn_eval.py` now reports precision, recall and F1 alongside exact match,
and a joint `sparsity` × `n_hidden` screen shows no material interaction: the 012
freeze `(0.04, 256)` is still the best cell at 0.953 exact. Under the rank read-out
precision and recall come out equal in every cell, confirming that a fixed output
cardinality forces extras and misses to cancel. Recorded in
[docs/experiments/014_bcpnn_metric_and_interaction.md](docs/experiments/014_bcpnn_metric_and_interaction.md).

Experiment 015 tests the last two open items and returns mixed results. A committed
reproduction harness replaces an unreplayable recurrence prototype: training-time
hidden recurrence fails (0.007–0.015 exact), while three recall-time updates improve
development exact completion from 0.967 to 0.983. The latter needs fresh-seed
confirmation before it changes the model. On a structured glyph-occlusion benchmark
(ten digits on a 5×5 pixel grid), sparse BCPNN trails a trivial nearest-stored-glyph
lookup at both exact pixel
recovery (0.44 versus 0.90 at 80% kept) and glyph identification (0.50 versus 0.90).
The sparse model also trails the feature-unit model on F1. An earlier report scored
the lookup's partial cue for completion while using its retrieved glyph for
identification; the corrected benchmark scores the retrieved glyph for both. Before
any larger image task, the read-out must be calibrated and the code's separation of
overlapping glyphs tested. Recorded in
[docs/experiments/015_bcpnn_recurrence_and_glyphs.md](docs/experiments/015_bcpnn_recurrence_and_glyphs.md).

Experiment 016 replaces the same-template glyph task with held-out shifted/noisy
variants and tests a paired input→hidden→output BCPNN decoder. On fresh seeds
500–519, paired reconstruction improves strongly over reusing the sparse model's
input read-out (F1 0.747 versus 0.505; recall 0.819 versus 0.534), but remains
below a label-aware nearest-training-variant lookup (F1 0.786; exact 0.368 versus
0.069). A development screen subsequently freezes a smaller, more balanced
decoder (`n_hidden=128`, sparsity 0.03, threshold 0): it confirms at F1 0.748.
The output decoder is therefore a validated improvement, while false positives
and glyph identification remain the constraints. This is explicitly a paired
denoising association result because clean targets are clamped during learning.
Recorded in
[docs/experiments/016_glyph_variants_reconstruction.md](docs/experiments/016_glyph_variants_reconstruction.md).

Experiment 017 establishes the first real-image pipeline: fixed MNIST-14 train,
validation, and test splits; 50% test occlusion; a pixel-frequency baseline,
nearest-training-image lookup, label-aware class prototype, sparse read-out, and
paired decoder. On 3,000 held-out images across digits 0–2, paired reconstruction
reaches F1 0.635 versus 0.423 for its sparse-readout predecessor, clearing its
predeclared scale-up gate. It trails nearest lookup (0.728) and class prototype
(0.718), so the next targeted mechanism is selectivity/competition rather than
claiming a general image-memory advantage. Recorded in
[docs/experiments/017_mnist14_paired_denoising.md](docs/experiments/017_mnist14_paired_denoising.md).

The first decoder-competition ablation in experiment 017 is a negative result:
uniform output inhibition raises precision but lowers F1 at every nonzero gain
(0.647 at gain 0 on validation versus 0.638 at 0.25 and 0.560 at 2.0). The
unchanged gain-0 decoder confirms at F1 0.635 on test. Any next inhibition
experiment therefore needs structured, assembly-specific competition rather than
global gain control.

A learned output-pixel co-occurrence recurrence is also negative: nonzero gains
slightly improve recall/class recovery but lower validation F1 (0.647 at gain 0,
0.644 at 0.01–0.02, 0.563 at 0.1). The unchanged arm confirms at test F1 0.635.
The remaining plausible competition experiment is therefore a separate learned
hidden assembly or inhibitory population, not another pixel-level feedback term.

Experiment 018 implements that separate hidden-assembly test. Winner-only local
input and paired clean-output prototype updates select 64 competitive assemblies
and threshold 0.4 on validation; the frozen setting confirms on the held-out
MNIST-14 test at F1 0.830 and class recovery 0.780. It clears the predeclared
decoder gate and beats the fixed lookup/prototype F1 baselines, but remains a
paired denoising result rather than unsupervised memory. The next scale test must
change one axis at a time (all ten digits or higher resolution) while retaining
held-out cues and the same baselines. Recorded in
[docs/experiments/018_mnist14_competitive_assemblies.md](docs/experiments/018_mnist14_competitive_assemblies.md).

Experiment 019 scales the same competitive prototype mechanism to all ten
MNIST-14 digits with held-out images and otherwise unchanged cues. It preserves
pixel F1 (0.807, above the 0.780 scale gate) but class recovery falls to 0.457,
well below the predeclared 0.75 requirement. More assemblies do not repair that
gap. The next mechanism should target cue-selectivity (such as sparse multiple
winners with local inhibitory normalization) and must retain the fixed
train-only lookup/prototype comparisons. Recorded in
[docs/experiments/019_mnist14_all_digits_assemblies.md](docs/experiments/019_mnist14_all_digits_assemblies.md).

Experiment 020 tests the targeted common-pixel correction: an information score
weights active cue pixels by their assembly enrichment relative to global input
frequency. It is decisively negative on validation (best F1 0.699 and class
recovery 0.103), so it does not consume the held-out test split. The next
selectivity test should retain raw overlap but allow a sparse, locally normalized
set of winners rather than a single winner. Recorded in
[docs/experiments/020_information_weighted_assemblies.md](docs/experiments/020_information_weighted_assemblies.md).

Experiment 021 keeps raw overlap but recalls a sparse locally normalized set of
top assemblies. It improves validation pixel F1 to 0.834, but class recovery
does not improve (best 0.456 versus 0.457 for the single-winner reference), so
it does not consume the held-out test split. The next selectivity intervention
should train a genuinely more balanced competitive code, for example through
homeostatic assembly-use adaptation, while reporting assembly use and digit
confusions. Recorded in
[docs/experiments/021_mnist14_multiwinner_assemblies.md](docs/experiments/021_mnist14_multiwinner_assemblies.md).

Experiment 022 tests the more balanced competitive code directly: a local
assembly-use trace penalizes frequent winners. It increases effective recent use
from 208.5 to as much as 252.8 of 256 assemblies, but lowers class recovery
(best nonzero-gain result 0.442 versus 0.457) and eventually F1. This identifies
the representation before competition, rather than use imbalance, as the more
plausible limitation. The next test should evaluate a local learned feature or
receptive-field population separately from the paired decoder. Recorded in
[docs/experiments/022_homeostatic_assembly_use.md](docs/experiments/022_homeostatic_assembly_use.md).

Experiment 023 tests that representation hypothesis with a learned local 3×3
patch code feeding the same paired decoder. It is negative: the best validation
F1 is 0.792 and the best class recovery 0.325, both below raw pixels, so it does
not use the held-out test split. The hard one-code-per-patch quantization loses
too much local detail. Further representation work must preserve richer local
evidence or the prototype should stop architecture search and report raw-pixel
competitive assemblies as its best validated result. Recorded in
[docs/experiments/023_receptive_field_assemblies.md](docs/experiments/023_receptive_field_assemblies.md).
