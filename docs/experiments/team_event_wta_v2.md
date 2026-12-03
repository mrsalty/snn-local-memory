# Experiment 033 — event-WTA v2: inhibition-only competition (negative)

Numbering note: the shared checkout already contains `030_*` and `031_*`
documents, and `032` is assigned to the parallel convolutional experiment, so
this proposal (called "exp 031, event-WTA v2" in the team plan) is filed as 033.

## Question

Experiment 026 replaced the experiment-025 top-k operation with one shared
inhibitory cell and scored chance (0.100) on validation. Two questions:

1. Was 026's chance score caused by the readout diverging, by the features
   collapsing, or by both?
2. Can a circuit built from mechanisms already validated in the literature
   recover experiment-025 accuracy with **no top-k anywhere**? The mechanisms are
   feedforward inhibition, fast lateral inhibition proportional to population
   activity, Diehl & Cook adaptive thresholds, per-sample post-spike-gated instar
   learning, and a normalised-LMS readout.

## Method

Code: `src/snn/event_wta.py`, `scripts/run_event_wta_classifier.py` and
`tests/test_event_wta.py`. Experiment-026 files are untouched. The experiment
uses the split from experiments 024–026: 54,000 training images, plus a
6,000-image class-stratified validation split made of the last 600 images of
each class.

- **Input.** Bernoulli pixel spikes over T = 8 steps. Presynaptic trace decay
  is 0.8.
- **Feature drive.** I_j = w_j·s_in − g_ff·(m·s_in). Here m is the weight vector
  of a single feedforward inhibitory cell. It tracks the mean feature weight
  vector as a running average (rate 0.1 per batch). The 1,024 unit-norm,
  non-negative prototypes are sampled from training images, as in experiment 025.
- **Lateral inhibition.**
  - Each input step has M = 4 voltage micro-steps.
  - Every feature spike is relayed by an inhibitory population, which subtracts
    g_lat from every feature voltage in the next micro-step. Inhibition is
    therefore proportional to the number of spikes.
  - After a spike the voltage resets to 0. Voltage is bounded below at −θ0.
- **Threshold.** θ0 is calibrated without labels: it is twice the median, over
  1,024 training images, of the best-matching initial prototype's expected
  per-step drive. The best match therefore reaches threshold in about 2 steps.
  θ0 is recalibrated per dataset and seed using the same rule. g_lat and θ+ are
  expressed as multiples of θ0.
- **Adaptive threshold.**
  - During training, θ_j increases by θ+ for each spike.
  - It decays with τ_θ = 10⁴ presentations.
  - It is frozen at evaluation.
- **Learning.** Δw_j = 0.2 · Σ_n s_jn (û_n − w_j) / Σ_n s_jn, followed by
  clamping to non-negative values and renormalisation.
  - s_jn is cell j's own spike count for sample n.
  - û_n is the normalised mean presynaptic trace for sample n.
  - Only samples on which a cell spiked move that cell. There is no
    batch-mean association, and labels never reach the encoder.
- **Readout.** NLMS delta rule, ΔV = 0.5 (t − y) hᵀ / (10⁻³ + ‖h‖²), applied to
  feature spike rates (count/T) for 20 epochs. The step size uses only the
  output neuron's own presynaptic input. The run asserts that all weights are
  finite.

The dense batched simulation and the renormalisation are implementation
conveniences.

## Predeclared decision

- **Diagnostic gate** (label-free, measured on validation spikes before any
  accuracy is computed):
  - 4–32 mean active features per example;
  - at least 90% of features fire on at least one validation image;
  - usage Gini below 0.6.
- **Primary gate** (unchanged from 026):
  - mean test accuracy ≥ 94.30% on MNIST and ≥ 82.71% on Fashion-MNIST;
  - the trained encoder beats its identically initialised no-learning control
    by ≥ 0.5 points on both datasets.
- **"Promising"**: ≥ 95.24% MNIST and ≥ 83.03% Fashion, with no top-k.
- **Iterations:** one principled iteration on the mechanism is allowed if
  diagnostics justify it. It must be selected on MNIST validation only.

## Stage 0 — attribution of the experiment-026 failure

The frozen 026 setting was: width 512, 8 steps, threshold 4, inhibition 1,
3 epochs, seed 0. It was rerun with the finite NLMS readout:

| Encoder | NLMS val. acc. | Readout finite | Mean pairwise prototype cosine | Active / example |
| --- | ---: | :---: | ---: | ---: |
| 026 trained | **10.00%** | yes | **1.000** | 512 / 512 |
| 026 untrained (same init) | 83.05% | yes | 0.397 | 495 / 512 |

The readout is now finite, but the trained encoder still scores exactly chance:
all 512 prototypes have converged to one vector (pairwise cosine 1.000). So 026
failed for both reasons:

- its own readout diverged (experiment 030);
- independently, its batch-averaged update collapsed the features completely.

Fixing the readout alone could never have rescued 026.

## Stage 1 + 2 — predeclared screen (MNIST validation, width 1,024, seed 0)

| g_ff | g_lat/θ0 | θ+/θ0 | Active/ex. | Usage | Gini | Silent | Gate | Val. acc. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 0.8 | 0.5 | 0 | 9.77 | 99.9% | 0.28 | 0 | pass | 93.48% |
| 0.8 | 0.5 | 0.05 | 3.40 | 100% | 0.27 | 3.7% | **fail** | — |
| 0.8 | 1 | 0 | 8.33 | 99.9% | 0.30 | 0 | pass | 93.70% |
| 0.8 | 1 | 0.05 | 2.72 | 99.9% | 0.29 | 0.9% | **fail** | — |
| 0.8 | 2 | 0 | 7.91 | 99.7% | 0.32 | 0 | pass | 93.23% |
| 0.8 | 2 | 0.05 | 2.25 | 99.6% | 0.32 | 0.3% | **fail** | — |
| 1.0 | 0.5 | 0 | 7.39 | 100% | 0.28 | 0 | pass | 94.03% |
| 1.0 | 0.5 | 0.05 | 3.19 | 100% | 0.26 | 3.7% | **fail** | — |
| 1.0 | 1 | 0 | 5.89 | 99.8% | 0.34 | 0 | pass | 94.42% |
| 1.0 | 1 | 0.05 | 2.53 | 99.6% | 0.28 | 0.8% | **fail** | — |
| 1.0 | **2** | **0** | 5.49 | 99.4% | 0.39 | 0 | pass | **94.62%** (frozen) |
| 1.0 | 2 | 0.05 | 2.04 | 99.9% | 0.31 | 0.2% | **fail** | — |

Main observations:

- **The circuit is sparse and non-collapsed without any top-k.** This is the
  first event circuit in the repo to achieve that: 5–10 active features of
  1,024, almost all features used, and Gini about 0.3.
- **Diehl & Cook thresholds over-sparsify here.** With θ+ = 0.05 θ0 and
  τ_θ = 10⁴, θ settles at about 1.6 θ0. That leaves 2–3.4 active features and up
  to 3.7% silent images, which fails the lower activity bound in every cell.
  Training-usage Gini does drop from about 0.3 to about 0.04.
- **The code carries very few spikes.** There are about 1.4–1.5 spikes per
  active feature, and 8–14 feature spikes per image in total.

The frozen configuration is g_ff = 1.0, g_lat = 2 θ0, θ+ = 0, M = 4, T = 8 and
3 epochs. Its validation accuracy of 94.62% is already 2.3 points below the
experiment-025 screen (96.92%).

## Stage 3 — confirmation (official test sets, seeds 0–2, frozen config)

Results are mean ± sample standard deviation over 3 seeds. The experiment-025
top-k encoder was rerun on the same seeds with `--topk`, and it reproduces
doc 025 exactly.

| Model | MNIST test | Fashion-MNIST test |
| --- | ---: | ---: |
| Event-WTA v2, trained (no top-k) | **93.44 ± 0.18%** | **73.54 ± 0.38%** |
| Same init, no learning (θ = 0) | 91.85 ± 0.19% | 79.24 ± 0.50% |
| Trained features, shuffled-label readout | 10.02 ± 0.77% | 10.93 ± 2.69% |
| Exp-025 spike-trace top-k encoder | 96.24 ± 0.04% | 84.03 ± 0.03% |
| Backprop MLP 784-1024-10, 3 epochs | 97.68 ± 0.16% | 86.33 ± 0.75% |
| Backprop MLP 784-1024-10, 20 epochs | 98.36 ± 0.26% | 89.19 ± 0.20% |

Per-seed values:

- **MNIST**, trained / control:
  - seed 0: 93.51 / 91.64
  - seed 1: 93.58 / 91.99
  - seed 2: 93.24 / 91.93
- **Fashion**, trained / control:
  - seed 0: 73.34 / 78.86
  - seed 1: 73.98 / 79.06
  - seed 2: 73.30 / 79.80

All readouts were finite. The MLP was trained with Adam (learning rate 10⁻³,
batch 128) on the same 54k split, using one fixed recipe with no tuning.

**Decision: the primary gate fails on both datasets.**

- MNIST is 93.44% against a gate of 94.30%. Learning beats its control by +1.59
  points.
- Fashion is 73.54% against a gate of 82.71%. Learning is **5.7 points worse**
  than its control.

The "promising" gate is not reached.

### Events (per test image, mean over seeds; reference-simulation counts, not energy)

| | MNIST | Fashion |
| --- | ---: | ---: |
| Micro-steps (T × M) | 32 | 32 |
| Input spikes | 831 | 1,799 |
| Feature spikes | 8.1 | 57.1 |
| Lateral-inhibitory relay spikes | 8.1 | 57.1 |
| FF-inhibitory active steps | 8 | 8 |
| Synaptic events (dense fan-out) | 8.7 × 10⁵ | 1.91 × 10⁶ |
| Active features / image (trained) | 5.33 | **40.6** |
| Active features / image (no-learning control) | 2.55 | 5.9 |
| Features never used on test | 0.5–0.6% | 3.1–3.9% |

Usage histogram, MNIST seed 0. The bins count how many test images each feature
fired on: [0, 1, 2–4, 5–9, 10–19, 20–49, 50–99, 100–199, 200–499, 500–999,
1000+]. The counts are 6, 2, 3, 14, 97, 538, 222, 142, 0, 0, 0. For Fashion
seed 0 they are 32, 6, 1, 2, 10, 36, 5, 62, **504, 366**, 0.

On Fashion the trained network leaves the diagnostic regime it was gated on:
40 active features per image, above the 32 upper bound, with most features
firing on 200–999 of the 10,000 test images.

## Diagnostics after the failure (validation only; no further selection)

**Graded-code iteration (the one allowed iteration).** The diagnostic was about
1.5 spikes per active feature, which suggests a quantised, near-binary code. The
iteration crossed the following, with g_ff = 1 and θ+ = 0:

- θ0 scale ∈ {1, 0.5};
- g_lat ∈ {0.25, 1, 2} θ0;
- readout code ∈ {rate, "slow synapse"}. The slow-synapse readout integrates a
  persistent current from each spike, so earlier spikes weigh more.

No cell beat the frozen 94.62%:

- At θ0 scale 1 with the slow-synapse code: 93.45 / 94.20 / 94.25%.
- At θ0 scale 0.5: 91.8–92.1% with 16–19 active features.

The iteration is rejected and no test run was made with it.

**Learning-gate variant.** In this variant only spikes emitted before the cell
received any lateral inhibition gate learning. It scored 94.38% / 94.02% at
g_lat = 1 / 2 θ0, against 94.42% / 94.62% for the spike gate. There was no
benefit.

**Features × inference-code decomposition** (seed 0, validation,
`scripts/decompose_event_wta.py`):

| Weight bank | Mean cosine | Event-WTA code | Top-16 graded code |
| --- | ---: | ---: | ---: |
| MNIST: sampled init | 0.396 | 92.37% | 95.60% |
| MNIST: event-WTA learned | 0.514 | 94.62% | 96.03% |
| MNIST: exp-025 top-k learned | 0.492 | 95.60% | 96.92% |
| Fashion: sampled init | 0.585 | 78.77% | 83.55% |
| Fashion: event-WTA learned | **0.681** | **74.58%** | **76.48%** |
| Fashion: exp-025 top-k learned | 0.574 | 82.67% | 84.43% |

The decomposition separates two deficits:

1. **Inference code.** The inhibition-only spike code costs 1.3–3.3 points
   relative to graded top-16 evidence on the same weights, on both datasets and
   for every weight bank. With about 1.5 spikes per winner, it carries rank but
   almost no margin information.
2. **Learning on Fashion.** The event-WTA learning rule collapses prototype
   diversity on Fashion. Mean cosine rises from 0.585 to 0.681, while
   experiment 025's rule lowers it to 0.574. The learned weights are worse than
   their initialisation under *both* codes, by 4.2 and 7.1 points.

The mechanism is positive feedback:

- Lateral inhibition arrives one micro-step late, so near-identical prototypes
  cross threshold together.
- Every co-active cell then moves towards the same sample.
- That makes them more similar, which causes more co-activation.

The process stays mild on MNIST, where about 5 cells are co-active, but runs
away on Fashion. Fashion images have about 2.2× more input spikes and more
similar classes, and the result is 40 co-active cells. This is a weaker form of
the experiment-026 collapse. Per-sample gating prevented complete collapse to
the mean, but it does not prevent clustering of co-winners.

## Conclusion

- **Positive.** The experiment-026 failure is fully attributed: it is feature
  collapse, not only readout divergence. An inhibition-only circuit can produce
  sparse, diverse, finite spiking features with no top-k, and on MNIST local
  learning improves it (+1.6 points over its control).
- **Negative.** It does not meet any accuracy gate.
  - MNIST: 93.44%, against 96.24% for top-k experiment 025 and 97.7% for a
    3-epoch matched-width MLP.
  - Fashion: learned features are 5.7 points *worse* than unlearned ones, at
    73.54%.
  - The experiment-025 bridge is not closed. Neither MNIST nor Fashion is within
    1 point of experiment 025.
- **Adaptive thresholds.** At the literature's relative magnitude they
  over-sparsify this short 8-step window. They need a target-rate (intrinsic
  plasticity) form, or the window must be longer.

### What would have to change (untested hypotheses for a follow-up)

1. **Resolve coincident crossings within a micro-step.** Options are more
   micro-steps, a stochastic or noisy threshold, or divisive same-step
   inhibition. Then only one or a few cells can learn per sample, which restores
   k-means-like winner learning.
2. **Use a homeostatic activity target** rather than θ+ accumulation. That keeps
   the active count in range across datasets with different input spike
   totals, which differ 2.2× between MNIST and Fashion.
3. **Recover graded margin information for the readout.** Options are more
   spikes per winner, for example a longer window with weaker post-spike
   inhibition, or a first-spike latency code as in the 031 pilot.

Even if all three work, the ceiling is experiment 025 (96.2 / 84.0), which is
still about 2 / 5 points below a matched-width MLP. The larger lever remains
convolutional patch features (experiment 032).

## Reproduction

From the worktree root, with `PY=.venv/bin/python`,
`D=data`, and `PYTHONPATH=src`:

```sh
$PY -m pytest -q tests/test_event_wta.py
$PY scripts/run_event_wta_classifier.py --stage stage0 --data $D/mnist --output outputs/033_stage0.json
$PY scripts/run_event_wta_classifier.py --stage screen --data $D/mnist --output outputs/033_screen.json
$PY scripts/run_event_wta_classifier.py --stage confirm --topk --freeze outputs/033_screen.json --data $D/mnist --output outputs/033_confirm_mnist.json
$PY scripts/run_event_wta_classifier.py --stage confirm --topk --freeze outputs/033_screen.json --data $D/fashion-mnist --output outputs/033_confirm_fashion.json
$PY scripts/run_mlp_baseline.py --data $D/mnist --output outputs/033_mlp_mnist.json
$PY scripts/run_mlp_baseline.py --data $D/fashion-mnist --output outputs/033_mlp_fashion.json
# iteration / diagnostics (validation only)
for code in rate slow_synapse; do for sc in 1.0 0.5; do
  $PY scripts/run_event_wta_classifier.py --stage screen --data $D/mnist --g-ff 1.0 --g-lat 0.25 1.0 2.0 --theta-plus 0.0 --theta0-scale $sc --readout-code $code --output outputs/033_iter_${code}_${sc}.json
done; done
for gate in spike uninhibited; do
  $PY scripts/run_event_wta_classifier.py --stage screen --data $D/mnist --g-ff 1.0 --g-lat 1.0 2.0 --theta-plus 0.0 --learn-gate $gate --control --output outputs/033_diag_${gate}.json
done
$PY scripts/decompose_event_wta.py --data $D/mnist --freeze outputs/033_screen.json --output outputs/033_decompose_mnist.json
$PY scripts/decompose_event_wta.py --data $D/fashion-mnist --freeze outputs/033_screen.json --output outputs/033_decompose_fashion-mnist.json
```

Raw JSON outputs are copied to `docs/experiments/results/team_event_wta_v2_*.json`. All runs
used CPU float32, 4 torch threads and torch 2.14. Each screen cell takes about
15–40 s, and each confirmation seed (including the top-k rerun) takes a few
minutes.

Before the formal screen, three implementation probes on MNIST validation were
run with g_ff = 1 and g_lat = 0.5 θ0:

- θ+ = 0, 1 epoch: 94.35%;
- θ+ = 0, 3 epochs: 94.03%;
- θ+ = 0.05 θ0, 3 epochs: 92.02%.

They confirmed only that the code ran and that θ+ over-sparsifies. The screen
grid was the predeclared one and was not changed after the probes.
