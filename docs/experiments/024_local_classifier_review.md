# Experiment 024 — audit and scalable local classifier baseline

Date: 27 September 2026. Status: completed rate-model candidate, two datasets,
three training seeds each; spike-driven learning remains an open milestone.

## Review of experiments 001–023

The original LIF, E/I, and plasticity code is a useful tested simulator, and the
early synthetic-memory failures exposed a real need for selective inhibition.
The BCPNN branch explored signed associations and modular competition. The image
branch then became a **rate-based competitive prototype learner**, separate from
the original spiking simulator. Its results do not establish spiking learning,
adaptive topology, or deep credit assignment. Fixed layers and backpropagation
are independent design decisions; none of the image experiments removes layers.

There are substantial evaluation and interpretation problems:

1. The legacy ten-class probe sums class-template intensities at active output
   pixels without normalizing template size. On clean, undamaged MNIST-14 test
   images it scores only **46.92%**. Cosine normalization of those same templates
   scores **80.14%**; squared-distance classification scores **80.54%**. Therefore
   its 45.7% reconstruction result could not diagnose memory identity in isolation.
2. Reproducing the frozen experiment-019 output on exactly its historical subset
   gives **45.7286%** under the old probe and **67.0652%** under cosine. Pixels and
   learned weights are identical. This is an evaluator audit, not a new trained
   model or a re-selection of the old candidate.
3. Slicing at most 1,000 examples per class does not produce 10,000 balanced test
   examples. Official MNIST test counts are 980, 1135, 1032, 1010, 982, 892, 958,
   1028, 974, 1009. Experiment 019 used **9,786**; the earlier three-class subset
   used **2,980**. Historical averages remain subset averages, but stated counts
   were wrong.
4. Experiment 020's global-frequency subtraction is identical for every
   competitor: `sum_i cue_i log p_i` cancels in argmax. It tests log prototype
   matching, not the claimed rare-pixel weighting. It also changes training
   winners, so it is not an isolated retrieval-only ablation.
5. Experiment 022 applies the homeostatic bias at recall as well as training.
   It cannot isolate whether balanced learning itself is harmful.
6. The patch encoder samples starts 0,2,4,6,8,10 with 3×3 patches and therefore
   omits the final image row and column. Hard coding, incomplete coverage and
   train/test corruption shift are competing explanations for its result.
7. Several comparisons mixed validation and test reference numbers or used
   rounded F1 ties. Failed variants support narrow implementation conclusions,
   not proofs that the whole mechanism family fails. The prior 0.75 probe gate
   was not calibrated against the evaluator on clean images.

Reproduce the audit with `python scripts/audit_class_recovery.py` in the project
venv. Historical code is retained; correction notices link here. We do not
retroactively promote failed runs or claim their outputs were re-evaluated when
only the frozen experiment-019 baseline was audited.

## Candidate and why it is useful

The [literature review](../literature/local_learning_review_2026.md) motivates
separating representation learning, label learning, and a subsequent spike bridge.
The new model is deliberately a small, comprehensible reference:

- Full **28×28 grayscale** input, normalized by its vector norm.
- 1,024 unit-norm competitive centroids, initialized from training images and
  trained for three epochs with winner-only Hebbian attraction. Updates are
  averaged within batches of 256, learning rate 0.2, then renormalized.
- At inference, the 16 strongest similarities survive inhibition by the next
  competitor's score. Their positive differences form a normalized sparse code.
  Equal positive scores have an explicit tie fallback to avoid silent activity.
- Ten output units learn labels with `delta V_cj = eta (target_c - output_c) h_j`,
  batch 128, 20 epochs, rate 1.0. No gradient or error is sent to the encoder.
  Prediction uses argmax; there is no output softmax in the candidate.

This is supervised classification with an unsupervised encoder. It needs labels,
but no clean target image, hidden error transport or autograd. The output rule is
an output-local squared-error gradient, so **"gradient-free" would be wrong**.
Top-k, vector normalization, minibatch averaging and a teacher signal are explicit
algorithmic assumptions. This is inspired by competitive learning, not a claimed
reproduction of SoftHebb, Forward–Forward, or a new learning algorithm.

## Protocol and controls

Each dataset uses 54,000 training images, disjoint 6,000 validation images (last
600 of each class in the official training file), and all 10,000 official test
images. Float32 CPU, four Torch threads. MNIST validation screens widths 256,
512, 1024 crossed with 4 and 16 active features, seed 0. The best validation
accuracy is **96.8667%**, at 1024/16. That configuration was written to JSON
before confirmation, then used unchanged on **Fashion-MNIST**. Both datasets use
seeds 0,1,2; test results did not select further configurations.

The raw-pixel linear softmax and 512-hidden-unit ReLU MLP are trained with Adam,
learning rate 0.001, 20 epochs, batch 256, on the same training split. They are
useful reference baselines, not exhaustively tuned or compute/parameter matched.
The candidate has 813,056 weights; the MLP has 407,050 parameters and the linear
baseline 7,850. Candidate feature computation is still dense despite sparse codes.
Thus accuracy over the linear baseline does not prove an efficiency advantage.

No-feature-learning control: same data-initialized centers and same locally
trained readout, but zero encoder updates. Shuffled-label control: same learned
features, readout trained on permuted labels. A predefined stress condition masks
each input pixel independently with probability 0.5. This differs from the older
MNIST-14 protocol and its metrics must not be directly compared with old F1.

## Full test results

Accuracy %, mean ± sample standard deviation across three training seeds:

| Model / condition | MNIST | Fashion-MNIST |
|---|---:|---:|
| Local competitive features + local label rule | **96.30 ± 0.13** | **84.71 ± 0.24** |
| No feature learning, same local label rule | 94.57 ± 0.03 | 83.34 ± 0.35 |
| Raw linear softmax, backprop | 92.74 ± 0.12 | 84.51 ± 0.13 |
| 512-unit MLP, backprop | **98.09 ± 0.01** | **88.68 ± 0.28** |
| Candidate, 50% pixel masking | 94.10 ± 0.02 | 82.56 ± 0.28 |
| Candidate, IF readout bridge, 32 steps | 96.30 ± 0.15 | 84.69 ± 0.18 |
| Candidate, IF readout bridge, 128 steps | 96.32 ± 0.14 | 84.75 ± 0.20 |
| Readout trained from IF counts, 32 steps | 96.26 | 84.61 |
| Candidate with shuffled training labels | 10.57 ± 1.01 | 9.32 ± 1.72 |

The Fashion-MNIST margin over linear softmax is small; do not claim a decisive
advantage from three seeds. Learning features improves over sampled exemplars
on both datasets. The nonlinear backprop baseline wins on both, using fewer
parameters. These are descriptive seed variations on shared test sets, not
confidence intervals from independent datasets.

The spike bridge integrates fixed analog feature currents into nonleaky IF
neurons with subtractive reset, then uses spike counts at the existing label
readout. That arm checks finite-window quantization only. An additional arm
trains the label readout from 32-step IF counts and confirms at 96.26% MNIST and
84.61% Fashion-MNIST (three seeds). The encoder still learns rates, the output
error remains analog, and updates average spike counts over windows rather than
implementing event-triggered synaptic traces. No event-driven speed, energy,
temporal learning, Dale-law compliance or on-chip implementation is demonstrated.

## Reproduction and artifacts

```sh
.venv/bin/python scripts/run_local_classifier.py --output outputs/local-screen.json
.venv/bin/python scripts/run_local_classifier.py --freeze outputs/local-screen.json --output outputs/local-confirm.json
.venv/bin/python scripts/run_local_classifier.py --data data/fashion-mnist --freeze outputs/local-screen.json --output outputs/fashion-confirm.json
```

Fashion-MNIST files were downloaded from the dataset authors' repository:
https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion.
The standard four gzip IDX names are expected. Dataset and source SHA256 hashes,
Python/Torch versions, actual counts, seeds, per-seed confusion matrices and
timings are in the retained JSON files:

- [Validation screen](results/024_mnist_screen.json)
- [MNIST confirmation](results/024_mnist_confirmation.json)
- [Fashion-MNIST transfer confirmation](results/024_fashion_confirmation.json)
- [MNIST spike-count readout training](results/024_mnist_spike_readout.json)
- [Fashion-MNIST spike-count readout training](results/024_fashion_spike_readout.json)

The runner hashes relevant sources; no checkpoint is required to deterministically
retrain. Local timing excludes controls/baselines and is not a hardware benchmark.
MNIST test images had already been used in previous project experiments, so this
is validation-selected confirmation, not a historically untouched test resource.
Fashion-MNIST provides an additional dataset with the MNIST configuration frozen.

## Decision

**Continue with this as a rate-level baseline for an SNN successor.** It shows
that useful image classification can be learned without hidden backpropagation;
the old 45.7% proxy was not a meaningful estimate of this possibility. It does
not yet match a straightforward nonlinear backprop network, and there is no
evidence that removing fixed layers or general-purpose scaling will follow.

The next concrete research gate is an actual spike-trained version within two
percentage points of this baseline on both datasets, with equal teacher access,
matched data exposure, and measured synaptic events/latency. If that fails, retain
the rate model as a local-learning reference and report the SNN bridge as failed.
Do not keep adding pixel heuristics or promise that persistence guarantees success.

For deeper models, reproduce the recent FF-SNN approach before claiming a new
alternative architecture. For continual memory, branch back to retrieval/retention
benchmarks; classifier accuracy alone does not establish associative memory.
