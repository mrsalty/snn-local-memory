# Experiment 032 — convolutional spike-trace patch features (P2)

Date: 3 December 2026. Status: completed; two datasets, three seeds each.
The accuracy part of the predeclared gate is met by the 032b readout iteration;
the "learned dictionary beats sampled patches" part is **not** met, so the gain
is reported as architectural (convolution, ON/OFF contrast coding, pooling,
readout), not as a result of local feature learning.

Numbering note: the main checkout already holds `030_*` and
`031_first_spike_pilot.md`; this experiment keeps the proposal's number, 032.

## Question

Is the experiment-024/025 ceiling (96.30 / 84.71 and 96.24 / 84.03 test, MNIST /
Fashion-MNIST) caused by whole-image prototypes rather than by local learning?
Does the experiment-025 winner-only spike-trace rule, applied to shared-weight
5×5 patches with ON/OFF input spikes and pooling, reach the in-protocol backprop
MLP on both datasets, and how much of any gain comes from learning rather than
from sampled patches?

## Method

Code: `src/snn/conv_competitive.py`, `scripts/run_conv_competitive_classifier.py`,
`tests/test_conv_competitive.py` (6 tests), `scripts/diagnose_conv_readout.py`,
`scripts/run_conv_spike_patch_confirm.sh`.

- **Split**: identical to 024 — 54,000 train, 6,000 validation (last 600 per
  class of the official training file), 10,000 official test. Float32, MPS for
  convolutions, 4 Torch threads.
- **Input (retina stage)**: each pixel is centred on its 5×5 neighbourhood mean
  and divided by that neighbourhood's deviation norm + 10/255 (Coates-style local
  contrast normalisation, applied per pixel so the result is a genuine 2-channel
  spike image rather than independently resampled overlapping patches — a
  disclosed deviation from "normalise each patch"). Positive/negative parts × gain
  3, clipped to [0, 1], are ON/OFF Bernoulli spike probabilities. The gain was fixed
  **before the screen** from MNIST-train input statistics only: the 99th percentile
  of non-zero ON values was 0.357, so gain 3 maps it to about 1 (1.8% saturated).
  T = 8 steps, presynaptic trace `trace = 0.8 trace + spike`.
- **Dictionary**: K unit-norm 2×5×5 prototypes initialised from sampled non-empty
  training patches. 2 passes × 1,000,000 uniformly located patches (fresh spike
  samples each draw), minibatch 1,000: the prototype with the highest cosine to a
  patch's mean trace wins and moves towards it, lr 0.2, minibatch-averaged per
  winner, renormalised (the 025 rule). Patches with no input spike cause no update
  (≈66% of MNIST draws are non-empty). No label reaches the encoder.
- **Encoding**: stride-1, padding-2 convolution of the trace with the prototypes,
  divided by the local trace norm (cosine). At each of the 28×28 locations the top-k
  of K maps survive with evidence = cosine − (k+1)-th cosine (the 024 rule), then
  unit-normalised per location; averaged over the 8 steps; sum-pooled on a 2×2
  (pool 14) or 4×4 (pool 7) grid. Top-k across maps and per-location
  normalisation are **disclosed centralised operations** (to be replaced by the P1
  event circuit). Feature outputs are graded evidence computed from spike traces,
  not emitted spike counts.
- **Readout**: features standardised with training-split mean/std (one-time affine
  step, disclosed), then a normalised delta rule, 20 epochs, batch 128,
  `dW = lr · h (t − y) / (1 + ||h||²)`:
  - **032 (predeclared)**: `y = hW` (NLMS, lr 0.5).
  - **032b (the one allowed iteration)**: `y = softmax(hW)` (output-local
    cross-entropy delta rule, lr 32). The softmax is a divisive normalisation shared
    by the ten output cells — a disclosed population operation. Both are supervised,
    output-local error rules; neither is gradient-free. All weights were checked
    finite (the code raises otherwise).

## Predeclared decision

Promising iff mean test ≥ 98.09 MNIST **and** ≥ 88.68 Fashion (the 024 backprop
MLP) **and** learned dictionary > sampled-patch control by ≥ 0.3 on both.
Otherwise the gain is architectural. Minimum useful outcome: ≥ 97.30 / 85.71
(+1 point over 024). Stretch: ≥ 99.0 / 90.0.

## Screen (MNIST validation, seed 0)

| K | k | grid | dim | 032 NLMS val | 032b softmax-delta val |
|---:|---:|---|---:|---:|---:|
| 64 | 4 | 2×2 | 256 | 96.80 | 98.22 |
| 64 | 4 | 4×4 | 1024 | 97.78 | 98.45 |
| 64 | 16 | 2×2 | 256 | 96.13 | 97.67 |
| 64 | 16 | 4×4 | 1024 | 97.03 | 98.23 |
| 128 | 4 | 2×2 | 512 | 97.37 | 98.53 |
| **128** | **4** | **4×4** | **2048** | **97.90** | **98.70** |
| 128 | 16 | 2×2 | 512 | 97.02 | 98.13 |
| 128 | 16 | 4×4 | 2048 | 97.67 | 98.47 |

Both screens select K=128, k=4, 4×4 pooling. Encoding took 56–88 s per cell for
60,000 images on MPS; dictionary learning ≈34 s; every prototype won at least once,
max win share 1.5%.

### Why the readout iteration (diagnostics, validation only)

With the predeclared NLMS the best cell (97.90) was below the validation MLP
(98.27, seed 0, same split; `docs/experiments/results/team_conv_spike_patch_032_mnist_validation_baselines.json`), so
the protocol's "one principled iteration" was used. Diagnostics on the frozen
features (`docs/experiments/results/team_conv_spike_patch_032_mnist_readout_diagnostic.json`):

| Readout on identical K128/k4/4×4 features | learned dict | sampled dict |
|---|---:|---:|
| NLMS 20 epochs, train / val | 97.52 / 97.90 | 97.56 / 97.95 |
| NLMS 60 epochs, val | 97.93 | 97.98 |
| Closed-form ridge least squares (LMS fixed point), val | 98.37 | 98.27 |
| Softmax layer trained by Adam (diagnostic only), train / val | 99.99 / 98.65 | 100.0 / 98.53 |

NLMS underfits: its training accuracy is below validation and its training
squared error (0.035) is far above the least-squares optimum (0.0235). Larger
steps (lr 1–12) or per-epoch annealing reached at most 98.05 val. Even the exact
least-squares solution (98.37) is below a softmax readout, so the squared-error
objective, not feature quality, was the bottleneck. The normalised softmax delta
rule was checked at lr {0.5, 2, 8, 32, 128} on these cached features
(97.43, 98.25, 98.67, 98.70, 98.72 val), lr 32 was fixed, and then the full
8-cell screen was re-run with it. The iteration changes only the readout; the
encoder, its learning rule and all constants are unchanged. Test data were not
used for any of these choices.

## Test results (frozen K=128, k=4, 4×4 grid, seeds 0–2)

Mean ± sample s.d. over three training and spike-sampling seeds. MNIST
configuration transferred unchanged to Fashion-MNIST.

| Model | MNIST | Fashion-MNIST |
|---|---:|---:|
| **032b: learned conv spike-trace dictionary + softmax-delta readout** | **98.65 ± 0.11** | **89.57 ± 0.11** |
| (i) sampled patches, no dictionary learning, same readout | 98.66 ± 0.14 | 89.66 ± 0.10 |
| (ii) random Gaussian unit-norm filters, same readout | 97.91 ± 0.06 | 88.01 ± 0.23 |
| 032 predeclared: learned dictionary + NLMS readout | 97.47 ± 0.06 | 88.09 ± 0.25 |
| sampled patches + NLMS | 97.49 ± 0.03 | 88.22 ± 0.29 |
| random filters + NLMS | 96.43 ± 0.15 | 87.01 ± 0.12 |
| shuffled training labels (learned features, 032b readout) | 10.11 ± 1.78 | 10.44 ± 1.19 |
| (iii) exp 024 FC competitive (doc 024) | 96.30 ± 0.13 | 84.71 ± 0.24 |
| exp 025 FC spike-trace (doc 025) | 96.24 ± 0.04 | 84.03 ± 0.03 |
| (iv) 512-unit MLP, backprop, re-run in this protocol | 98.18 ± 0.07 | 88.85 ± 0.01 |
| matched CNN, backprop (ON/OFF input, 128 5×5 filters, ReLU, 4×4 avg pool, linear; Adam, 20 epochs) | 98.26 ± 0.11 | 88.94 ± 0.18 |
| small CNN, backprop (conv32-conv64-fc128, Adam, 20 epochs) | 99.13 ± 0.12 | 91.81 ± 0.28 |

Per-seed (032b learned): MNIST 98.52, 98.73, 98.69; Fashion 89.69, 89.55, 89.48.
Backprop references use Adam lr 0.001, batch 256, 20 epochs, the 024 recipe; they
are not tuned. The matched CNN has the same width, receptive field, pooling grid
and linear head as the local model but learns its filters end to end; its only
architectural difference is ReLU instead of per-location k-WTA.

### Activity and cost (seed 0, test set)

| | MNIST | Fashion |
|---|---:|---:|
| Input spikes per image (8 steps, ON+OFF) | 936 | 1,503 |
| Approx. synaptic events per image (dense-conv count: spikes × K × 25) | 3.0 M | 4.8 M |
| Locations with any active feature | 65.8% | 85.8% |
| Active feature maps per active location (union over 8 steps; k=4 per step) | 7.9 | 8.3 |
| Dictionary learning (2 M patches, MPS) | 21–35 s | 21 s |
| Encoding 64,000 images (MPS) | 74 s | 73 s |

These are counts, not energy claims; the reference code computes the convolution
densely. The 128 dictionary weights × 50 = 6,400 encoder synapses are far fewer
than 024's 813k, but the readout has 20,480 weights.

## Decision against the gate

- Accuracy: 98.65 ≥ 98.09 MNIST and 89.57 ≥ 88.68 Fashion — **met** (also above the
  re-run MLP, 98.18 / 88.85, and the width-matched backprop CNN, 98.26 / 88.94), but
  only with the 032b readout. The predeclared 032 NLMS readout gives 97.47 / 88.09 and
  fails the MNIST accuracy gate.
- Learned − sampled ≥ +0.3 on both: **not met** (−0.01 MNIST, −0.09 Fashion).
- Therefore, as predeclared, the result is **architectural, not learned**.
- Minimum useful outcome (≥ 97.30 / 85.71): met by both readouts; 032b is +2.35 /
  +4.86 over 024. Stretch (99.0 / 90.0): not met.

## Honest conclusion

Moving the same kind of label-free, spike-trace competitive coding from whole
images to shared-weight 5×5 ON/OFF patches with pooling removes most of the gap
to backprop: 98.65 / 89.57, above a backprop MLP and a backprop CNN of the same
width trained with the same recipe, and 0.5 / 2.2 points below a two-layer
backprop CNN. Nothing is transported back to the encoder, which never sees a label.

The winner-only dictionary learning contributes nothing measurable at test. Data-
sampled patches are just as good, and random filters are 0.75 / 1.6 points worse.
This repeats Coates & Ng's finding that patch normalisation, dense stride, pooling
and the classifier matter more than the dictionary algorithm. The second
contributor is the readout. Changing from squared-error to cross-entropy delta
learning adds 1.2 / 1.5 points on identical features. So this experiment shows
that the **architecture** works, not that **local learning** helps. It does not
show depth, and it does not show an end-to-end event-driven circuit. The top-k
across maps, per-location normalisation, standardisation and the softmax output
normalisation are all centralised operations. The readout is a supervised error
rule, not gradient-free.

Caveats. The 032b readout was chosen after the predeclared readout failed on
validation; the test was run once afterwards. Three seeds on fixed test sets.
Backprop baselines are untuned 20-epoch Adam runs. MPS kernels are not bit-
reproducible.

## Next steps

1. Put the P1 event circuit inside this conv layer instead of top-k. The k=4 per
   location needs sparse, fast lateral inhibition across 128 maps.
2. Make learning matter. Run a second conv-competitive layer on pooled first-layer
   codes (where sampled patches are a much weaker baseline, as SoftHebb/Falez
   found), or use a label- or reward-modulated (three-factor) dictionary update.
   Gate it against the sampled-patch control again.
3. Replace standardisation and softmax with local equivalents (running
   homeostatic mean/variance per feature; divisive normalisation among output
   cells), and report the cost of each.

## Reproduce

```sh
export PYTHONPATH=src PY=.venv/bin/python D=data
$PY -m pytest -q tests/test_conv_competitive.py
$PY scripts/run_conv_competitive_classifier.py --data $D/mnist --output docs/experiments/results/team_conv_spike_patch_032_screen.json
$PY scripts/run_conv_competitive_classifier.py --data $D/mnist --baselines --seeds 0 --output docs/experiments/results/team_conv_spike_patch_032_mnist_validation_baselines.json
$PY scripts/diagnose_conv_readout.py --data $D/mnist --output docs/experiments/results/team_conv_spike_patch_032_mnist_readout_diagnostic.json
$PY scripts/run_conv_competitive_classifier.py --data $D/mnist --readout softmax_delta --output docs/experiments/results/team_conv_spike_patch_032b_screen.json
sh scripts/run_conv_spike_patch_confirm.sh   # MNIST + Fashion test confirms, then backprop references
```
