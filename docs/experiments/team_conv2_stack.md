# Team experiment — conv2 stack: a second locally learned conv-competitive layer

Date: 3 December 2026. Status: **completed; gate not met.** In the stack, learned
layer 2 is about equal to sampled patches (+0.10 / +0.00), and the stack reaches
98.95 / 89.94. The "Predeclared protocol" section was written before any layer-2 code
touched MNIST or Fashion-MNIST data and has not been edited since.

Unnumbered: other agents already use 030–034 in the main checkout.

## Question

Experiment 032 reached 98.65 / 89.57 test (MNIST / Fashion-MNIST, seeds 0–2) with one
layer of label-free winner-only conv patch prototypes over ON/OFF Bernoulli spike
traces. But sampled patches did as well as learned ones (98.66 / 89.66), so local
learning added nothing. Analog input looked better than spikes (99.05 vs 98.67 on
MNIST validation, seed 0, reviewer check).

Can a **second** locally learned conv-competitive layer, trained with the same
winner-only instar rule on frozen layer-1 sparse codes, (a) make local plasticity
matter, i.e. beat a sampled-patch layer-2 dictionary, and (b) push the stack toward
99.0 MNIST / 90.5 Fashion-MNIST?

## Predeclared protocol

### Fixed layer 1 (the 032b frozen configuration, unchanged)

ON/OFF local-contrast-normalised Bernoulli input, gain 3, T = 8 steps, presynaptic
trace `x(t) = 0.8 x(t−1) + spike(t)`; K1 = 128 unit-norm 2×5×5 prototypes learned
by the winner-only instar rule (2 passes × 1,000,000 patches, lr 0.2, minibatch
1,000), per-location top-k1 = 4 with the 024 evidence rule, per-location unit
normalisation. Layer-1 dictionary learning is re-run for every seed exactly as in
032, then frozen. Layer-1 features for the readout are the 032 ones: per-step
activity averaged over 8 steps, sum-pooled on a 4×4 grid (pool 7) → 2,048.

### Layer 2 (new)

- **Input**: at every step t, the layer-1 activity map `a1(t)` (`[128, 28, 28]`,
  non-negative, ≤ 4 active maps per location) is **2×2 sum-pooled** to
  `u(t)` (`[128, 14, 14]`) (fixed, not screened). Layer 2 keeps the same kind of
  trace as layer 1: `s(t) = 0.8 s(t−1) + u(t)`. `u(t)` is graded k-WTA evidence,
  not emitted spikes (as in 032, disclosed).
- **Dictionary**: K2 unit-norm 128×3×3 prototypes (1,152-d). Initialised from
  sampled non-empty patches of the step-averaged trace `mean_t s(t)` of training
  images. Learning: the **same** winner-only instar rule as layer 1 — for each
  patch the prototype with highest cosine wins; winners move towards the
  minibatch mean of their (unit-normalised) patches with lr 0.2; renormalise.
  Two passes; each pass draws 20,000 random training images (fresh spike samples),
  50 uniformly located 3×3 patches per image (≈ 1,000,000 patches before dropping
  empty ones), minibatch 1,000. (Layer 1 draws one patch per image; drawing many
  patches per image is a disclosed cost-saving deviation because each layer-2
  patch requires a full layer-1 pass.) No label reaches either layer.
- **Encoding**: stride-1, padding-1 cosine of `s(t)` with the prototypes; per
  location top-k2 with evidence = cosine − (k2+1)-th cosine; unit-normalise per
  location; average over the 8 steps; **sum-pool** to a G×G grid
  (`adaptive_avg_pool2d` × bin area; 14 → 2×2 uses 7×7 bins, 14 → 4×4 uses the
  PyTorch adaptive bins of 4 with overlap 1).
- **Readouts** (the 032b readout, unchanged): training-split standardisation, then
  the normalised softmax delta rule, lr 32, 20 epochs, batch 128, eps 1.
  - **Primary: concatenated [layer-1 2,048 | layer-2 K2·G²] features** ("the stack").
  - Secondary: layer-2 features alone.

### Validation screen (MNIST, seed 0, 54k train / 6k validation, the 024 split)

K2 ∈ {128, 256} × k2 ∈ {4, 8} × G ∈ {2×2, 4×4} = 8 cells, learned layer 2 only.
**Freeze** the cell with the highest primary (concat) validation accuracy; ties
(within 0.05) go to fewer features. Test data are loaded only with the frozen file.

### Test confirmation (seeds 0–2, MNIST, then the frozen config unchanged on Fashion)

Per seed, one shared spike pass (same input spikes, same layer 1) feeds all
layer-2 variants, so learned/sampled/random comparisons are paired. Rows, all with
the same readout:

1. **Learned stack** (primary, concat) and learned layer 2 alone.
2. (a) **Sampled layer-2 patches**: the layer-2 initialisation with zero learning
   passes (same seed), concat and alone.
3. (b) **Random unit-norm Gaussian layer-2 filters**, concat and alone.
4. (c) **Layer 1 only** (the 032 model, 2,048 features).
5. (d) **Analog stack**: the whole pipeline (layer-1 learning, layer-2 learning,
   encoding) with the Bernoulli draw replaced by its expectation
   (`spike(t) = p`), concat, alone and layer-1-only.
6. (e) **Shuffled training labels**, learned stack concat.

### Gate (predeclared)

**Promising** iff, on the primary readout (mean of 3 seeds):
learned − sampled ≥ +0.3 points on **both** MNIST and Fashion-MNIST, **and**
learned stack ≥ 99.0 MNIST **and** ≥ 90.5 Fashion-MNIST.
Partial outcomes are reported for each clause separately. The learned − sampled
gap on layer-2-only features is reported as secondary evidence, not as the gate.

**Separate spike-vs-analog verdict**: gap = analog stack − spike stack (concat,
mean of 3 seeds). "Spikes cost accuracy" if gap ≥ +0.2 on a dataset; "no
measurable spike cost" if |gap| < 0.2.

### Diagnostics

Layer-2 win histogram during learning (never-won prototypes, max win share);
encode-time usage (fraction of prototypes never active on the evaluation set);
active layer-2 units per active location; layer-1 input spikes per image; dense
event counts (layer 1: spikes × K1 × 25; layer 2: non-zero `u(t)` entries × K2 × 9,
summed over steps). Counts, not energy claims.

### Allowed iteration

At most one, justified only by **validation** diagnostics, disclosed: e.g. if
> 25 % of layer-2 prototypes never win or one prototype takes > 10 % of wins
(collapse), or if the learned concat does not exceed layer-1-only validation
(98.70), first diagnose readout vs features on cached validation features
(iterative readout vs closed-form least squares / Adam softmax) before touching
the encoder. Never on test numbers.

### Compute

Shared machine: `torch.set_num_threads(3)`, MPS for convolutions, ~2.5 h budget.
Features cached as float16 in memory (cast to float32 for the readout).

---

*Everything below was written after the runs.*

## Validation screen (MNIST, seed 0) — `results/team_conv2_stack_screen.json`

Layer-1 only on the same run: **98.78** val. (032b reported 98.70 for the same config.
The difference comes from a different layer-1 dictionary draw and MPS
nondeterminism.)

| K2 | k2 | grid | concat dim | **concat val** | layer-2-only val |
|---:|---:|---|---:|---:|---:|
| 128 | 4 | 2×2 | 2,560 | 98.83 | 98.63 |
| 128 | 4 | 4×4 | 4,096 | 98.88 | 98.95 |
| 128 | 8 | 2×2 | 2,560 | 98.87 | 98.80 |
| 128 | 8 | 4×4 | 4,096 | 99.00 | 98.97 |
| 256 | 4 | 2×2 | 3,072 | 98.97 | 98.87 |
| 256 | 4 | 4×4 | 6,144 | 99.00 | 98.95 |
| **256** | **8** | **2×2** | **3,072** | **99.02** | 98.93 |
| 256 | 8 | 4×4 | 6,144 | 99.03 | 99.00 |

**Frozen**: K2 = 256, k2 = 8, 2×2 grid. The best cell (99.03) is within the
predeclared 0.05 tie band, so the rule picks the cell with fewer features. The
whole screen spans 0.2 points, which is about the size of seed noise.

Layer-2 learning was healthy, so no iteration was used. No prototype failed to win
(K2 = 256: wins per prototype ranged from 2,514 to 13,659, median 6,961, max share
0.78%). Every prototype was active on validation, and the max usage share was 0.75%.
Learning (2 × 20k images, ≈ 1.76 M non-empty patches) took 53 s. Encoding 60k images
took 126 s (K2 = 128) and 172 s (K2 = 256). One softmax-delta readout took 2–6 s.

## Test results (frozen K2 = 256, k2 = 8, 2×2 grid; seeds 0–2)

Mean ± sample s.d. over three seeds. Each seed re-learns both dictionaries and
redraws the spikes. The MNIST configuration was transferred **unchanged** to
Fashion-MNIST. All rows use the 032b softmax-delta readout. The spike rows share one
spike pass per seed, so their differences are paired. Raw data:
`results/team_conv2_stack_{mnist,fashion}_{spike,analog}.json`, logs in
`results/team_conv2_stack_logs.txt`.

| Model | MNIST | Fashion-MNIST |
|---|---:|---:|
| **Learned stack, concat [L1 2,048 \| L2 1,024] (primary)** | **98.95 ± 0.07** | **89.94 ± 0.21** |
| Learned layer 2 alone (1,024) | 98.75 ± 0.03 | 87.33 ± 0.12 |
| (a) Sampled layer-2 patches, concat | 98.85 ± 0.09 | 89.93 ± 0.10 |
| (a) Sampled layer-2 patches, alone | 98.65 ± 0.05 | 86.98 ± 0.33 |
| (b) Random unit-norm layer-2 filters, concat | 98.78 ± 0.12 | 89.54 ± 0.04 |
| (b) Random layer-2 filters, alone | 97.94 ± 0.01 | 85.65 ± 0.25 |
| (c) Layer 1 only (the 032 model, re-run) | 98.70 ± 0.11 | 89.62 ± 0.17 |
| (d) Analog stack, concat | 99.15 ± 0.03 | 90.64 ± 0.08 |
| (d) Analog layer 2 alone | 98.99 ± 0.01 | 88.26 ± 0.21 |
| (d) Analog layer 1 only | 98.96 ± 0.01 | 90.54 ± 0.04 |
| (e) Shuffled training labels, learned stack concat | 10.23 ± 2.35 | 10.77 ± 1.22 |
| *Doc 032*: learned L1 / sampled L1 | 98.65 / 98.66 | 89.57 / 89.66 |
| *Backprop, 032 protocol, untuned*: MLP-512 / width-matched CNN / small CNN | 98.18 / 98.26 / 99.13 | 88.85 / 88.94 / 91.81 |

Per seed (primary learned stack): MNIST 99.03, 98.93, 98.90; Fashion 89.86, 90.17,
89.78. Training accuracy of the primary readout was 99.68–99.69 (MNIST) and
94.41–94.51 (Fashion).

Paired differences, per seed (0, 1, 2) → mean:

| Contrast | MNIST | Fashion-MNIST |
|---|---|---|
| **learned − sampled, concat (gate)** | +0.18, −0.01, +0.13 → **+0.10** | +0.01, +0.13, −0.13 → **+0.00** |
| learned − sampled, layer 2 alone | +0.15, +0.06, +0.09 → +0.10 | +0.31, +0.14, +0.61 → +0.35 |
| learned − random, concat | +0.30, +0.01, +0.21 → +0.17 | +0.30, +0.60, +0.29 → +0.40 |
| learned stack − layer 1 only | +0.33, +0.12, +0.30 → +0.25 | +0.41, +0.39, +0.16 → +0.32 |
| analog stack − spike stack | +0.09, +0.21, +0.28 → +0.19 | +0.74, +0.42, +0.95 → +0.70 |
| analog L1 − spike L1 | +0.25, +0.14, +0.37 → +0.25 | +1.10, +0.71, +0.95 → +0.92 |

(The analog rows come from a separate pass with their own learned dictionaries, so
they are paired with the spike rows by seed but not by spike sample.)

### Diagnostics (seed 0, test set; all seeds in the JSON)

| | MNIST spike | Fashion spike | MNIST analog | Fashion analog |
|---|---:|---:|---:|---:|
| Layer-1 input spikes / image (8 steps; expected count for analog) | 936 | 1,503 | 936 | 1,503 |
| L1 dense events / image (spikes × 128 × 25) | 3.0 M | 4.8 M | 3.0 M | 4.8 M |
| L1 active maps per active location (union over 8 steps) | 7.9 | 8.3 | 4.0 | 4.0 |
| L2 non-zero inputs `u(t)` / image, summed over steps | 10,400 | 14,082 | 9,280 | 12,758 |
| L2 dense events / image (non-zero inputs × 256 × 9) | 24.0 M | 32.4 M | 21.4 M | 29.4 M |
| L2 active locations (of 14×14) | 88.2% | 95.5% | 88.9% | 95.9% |
| L2 active prototypes / active location: learned / sampled / random | 10.6 / 11.1 / 16.5 | 11.5 / 12.0 / 16.8 | 8.0 | 8.0 |
| L2 prototypes never active on test (all variants) | 0 | 0 | 0 | 0 |
| L2 max usage share: learned / sampled / random | 0.72 / 0.68 / 1.06% | 0.70 / 0.71 / 1.40% | 0.78% | 0.96% |

Layer-2 learning never collapsed. In every seed, dataset and input mode, every
prototype won during learning: the lowest per-prototype win count was 1,280 (Fashion
analog, seed 2), and the max win share was ≤ 1.16%. The learned dictionary spreads
usage more evenly than the sampled one: least-used prototype 35.6k vs 21.9k active
(location × image) events on MNIST, and 39.3k vs 14.2k on Fashion. Random filters
concentrate usage more and need more active units per location. With spikes, the
union over 8 steps is about 1.3–2× k, because different units win on different
steps. With analog input, every step is the same, so the union is exactly k.

Cost: layer-2 learning took about 88 s per seed. Encoding 64k images through the
stack with three layer-2 dictionaries took about 410 s per seed with the two
datasets running concurrently on MPS. Later analog seeds were slower (up to 610 s)
because the machine was shared. These are counts, not energy claims. The reference
code computes the convolutions densely. **Layer 2 has about 8× the dense event count
of layer 1**, for +0.25 / +0.32 points.

## Decision against the gate

- **learned − sampled ≥ +0.3 on both (primary, concat)**: **not met**. +0.10 MNIST
  and +0.00 Fashion. The per-seed differences straddle zero on both datasets.
- **Stack ≥ 99.0 MNIST and ≥ 90.5 Fashion**: **not met**. 98.95 (one of three seeds
  reached 99.03) and 89.94 (best seed 90.17).
- **Verdict: not promising.** As predeclared, layer-2 local learning does not
  measurably beat sampled layer-2 patches in the stack.
- Secondary (reported, not gated): on layer-2 features **alone**, learned beats
  sampled on all three seeds on both datasets: +0.10 MNIST, +0.35 Fashion.
- **Spike-vs-analog verdict (separate, predeclared 0.2 line)**: MNIST stack +0.19,
  which is "no measurable spike cost" by the rule, although all three seeds are
  positive and layer 1 alone shows +0.25. Fashion stack +0.70: **spikes cost
  accuracy**. The T = 8 Bernoulli input is the largest accuracy loss in the
  pipeline, larger than anything layer 2 adds, and largest on the harder dataset.
- The analog control (d) reaches 99.15 / 90.64, above both accuracy thresholds. It is
  a control, not the primary model, so it does not satisfy the gate. It also had no
  analog sampled-patch control, so it says nothing about whether learning matters
  under analog input.

## Honest conclusion

A second winner-only conv-competitive layer on frozen layer-1 codes is a real but
small **architectural** improvement: +0.25 MNIST and +0.32 Fashion over layer 1
alone, paired, with all six seed-differences positive. At 98.95 / 89.94 it is the
best spiking result in this line of work. It still misses 99.0 / 90.5, and it stays
0.2 / 1.9 points below the untuned two-layer backprop CNN.

The main question gets a mostly negative answer. In the predeclared stack, **local
plasticity at layer 2 still does not beat sampled patches** (+0.10 / +0.00). There is
a weaker positive signal. When layer 2 must carry the classification alone, the
learned dictionary beats sampled patches on every seed (+0.10 / +0.35). It also beats
random filters by 0.8 / 1.7, and it uses its prototypes more evenly. So the instar
rule does capture some layer-1 co-activation structure that sampled patches lack.
That information is largely redundant with the layer-1 features already given to
the readout. The predeclared primary (concat) was the harder test for learning, and
learning fails it. The 0.3 effect on layer-2-only Fashion is a post-hoc observation
on a secondary readout, not a confirmed result.

The bigger lever is the input code. Replacing the Bernoulli draw by its expectation
gains +0.19 / +0.70 on the stack and +0.25 / +0.92 on layer 1 alone. With analog
input, a single layer already gives 98.96 / 90.54, which is better on Fashion than
the spiking two-layer stack.

Caveats:

- The screen spans only 0.2 points, and the frozen cell was chosen by a tie-break.
- Three seeds on fixed test sets.
- The layer-2 learner draws 50 patches per image, which differs from layer 1.
- Top-k, per-location normalisation, standardisation and softmax are centralised
  operations.
- Layer-2 inputs are graded k-WTA evidence, not emitted spikes.
- MPS kernels are not bit-reproducible. This run re-ran layer 1 alone at
  98.70 / 89.62, against 98.65 / 89.57 in doc 032.
- The backprop references are the untuned 032 ones. A teammate's tuned baselines
  should replace them in any comparison.

No iteration was used. Validation showed no collapse (0 never-won prototypes), and
the learned concat (99.02) exceeded layer 1 alone (98.78), so neither predeclared
trigger fired.

## Next steps

1. Attack the spike cost before adding depth. Options: more steps (T = 16 or 32), or
   a lower-variance input code such as deterministic rate or first-spike latency.
   Measure the layer-1 analog − spike gap against events per image.
2. If learning is to matter, give layer 2 something sampling cannot provide. Options:
   a label- or reward-modulated (three-factor) instar, or a design where layer 2
   replaces rather than supplements the layer-1 readout features. That is the regime
   where learned already beat sampled on every seed, and it needs a fresh predeclared
   test.
3. Reduce layer-2 cost before scaling: K2 = 128 was within 0.15 val.

## Reproduce

```sh
export PYTHONPATH=src PY=.venv/bin/python D=data
$PY -m pytest -q tests/test_conv2_stack.py tests/test_conv_competitive.py
$PY scripts/run_conv2_stack.py --data $D/mnist --output outputs/conv2_screen.json
sh scripts/run_conv2_confirm.sh   # spike + analog parts, MNIST then Fashion
$PY scripts/summarise_conv2_stack.py outputs
```

In this run the confirm was executed as two concurrent per-dataset jobs with the
same commands as `run_conv2_confirm.sh`.

Code:

- `src/snn/conv2_stack.py`: new.
- `src/snn/conv_competitive.py`: the 032 code, plus a backward-compatible `analog`
  flag and a patch-size-generic `competitive_activity`. The default behaviour is
  unchanged, and a test checks it.
- `scripts/run_conv2_stack.py`, `scripts/run_conv2_confirm.sh`,
  `scripts/summarise_conv2_stack.py`.
- `tests/test_conv2_stack.py`: 6 tests.

The 032 files (`run_conv_competitive_classifier.py`, `diagnose_conv_readout.py`,
`run_conv_spike_patch_confirm.sh`, `test_conv_competitive.py`, `snn/mnist.py`, doc 032) were
copied unchanged from the 032 worktree so that this branch is self-contained.
