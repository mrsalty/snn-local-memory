# Team CIFAR-10 reference ladder (R1 backprop-same-arch, R2 standard CNN, R3 floors, R4 label-free instar)

Status: protocol predeclared 2026-12-03 15:35 CET, before any CIFAR-10 data was loaded
(the dataset was still downloading). Results are appended below the protocol.

**Shared code for teammates (copy as-is):**
- Loader / split / preprocessing / IF coder:
  `src/snn/cifar.py`
  (`load_split()`, `onoff()`, `if_rate()`; torch + numpy + stdlib only).
- Architecture, shared readout, local learners, backprop nets:
  `src/snn/cifar_ladder.py`
  (`cos_topk`, `local_forward`, `encode_local`, `readout_pool`, `softmax_delta_readout`).
- Runner: `scripts/run_cifar_reference_ladder.py`.

## Question

At each depth D in {1,2,3,4} of one fixed convolutional family, where do (R1) end-to-end
backprop through the local architecture, (R2) a standard BN-ReLU CNN, (R3) no-learning
dictionaries and (R4) label-free winner-only instar learning land on CIFAR-10, all
read out by the same supervised softmax-delta readout? R1 is the ceiling a local learner
can hope for with this architecture; R3 is the floor that a local learner must beat.

## Predeclared protocol

### Data (shared spec)
- `data/cifar-10/cifar-10-batches-py`. Train 50k: the last 500 images of each class
  (file order, batches 1..5) are validation (5k); the remaining 45k are training.
  Official 10k test used only for frozen confirms. **No data augmentation in any arm.**
- Input (all arms): per-image, per-colour-channel local contrast normalisation
  (5x5, zero padding, eps = 10/255), then ON = clip(3z, 0, 1), OFF = clip(-3z, 0, 1)
  -> **6 channels** of firing probabilities in [0, 1]. LCN chosen (not ZCA) because it is
  per-image and matches the repo's MNIST retina; it is fixed, not tuned.

### Architecture (all arms)
L1 = 5x5 conv width 256; L2..L4 = 3x3 conv width 256; 2x2 pooling after each layer
(32 -> 16 -> 8 -> 4 -> 2). Cosine arms (R1, R3, R4): unit-norm filters, cosine to the
input patch, per-location top-k evidence with k = 8 (k-th minus (k+1)-th cosine),
per-location unit norm, 2x2 **average** pooling. R2: conv (no bias) + BatchNorm + ReLU +
2x2 **max** pooling.

### Shared readout (all arms, all depths)
Features = every layer's post-pool map average-pooled to a min(4, side) grid,
concatenated (D=1: 4096; D=2: 8192; D=3: 12288; D=4: 13312 features).
Readout = repo softmax-delta rule (normalised: dW = lr h (t - softmax(hW)) / (eps + ||h||^2))
on train-standardised features: **lr 0.5, eps 1, batch 128, 20 epochs**, zero init,
seed = run seed. Fixed in advance, not tuned. For R1/R2 the network's own end-to-end
linear head (same feature geometry) is reported as a secondary number.

### Spiking
Deterministic IF coder (v0 = 0.5, v += p, spike if v >= 1, v -= 1), T = 4, applied to
the input probabilities and to every cosine layer's post-top-k activity (values in [0,1]
because of the per-location unit norm). Each layer integrates its full T-step input
window and then fires with constant drive (layer-sequential, not step-streamed:
disclosed simplification); the inter-layer message is the 2x2 average of spike rates.
Feature spikes per image = sum of layer spike counts; synaptic events per image =
sum over layers of (presynaptic spikes x 256 x kernel^2), a dense-conv fan-out count
(no energy claim). R2 (BN + ReLU, unbounded activations) is a non-spiking reference:
it is run in analog only.
- Screening (seed 0) is analog; frozen confirms of R1/R3/R4 are IF at T = 4 over
  seeds 0-2, and the seed-0 IF-minus-analog difference is reported.

### Arms
- **R1 backprop, same architecture**: cosine top-k layers trained end to end with
  cross-entropy through the hard top-k (as `cnn2_wta`, `grad="hard"`), linear head on the
  shared feature geometry. AdamW, per-step cosine schedule to 0, batch 128, **8 epochs** (amended to 4, see A1),
  fp16 autocast on MPS for training (features extracted in fp32). Filters init Gaussian.
  Tuning (val, seed 0, D = 2, full 8 epochs): lr in {1e-3, 3e-3}, wd = 5e-4; the
  chosen lr is frozen for all depths.
  After training, features are frozen and the shared readout is fit (analog and IF).
- **R2 standard CNN**: same widths and kernel sizes, conv+BN+ReLU+maxpool, linear head
  on the shared feature geometry. AdamW + cosine, batch 128, 8 epochs (amended to 4, see A1), fp16 autocast.
  Tuning (val, seed 0, D = 2, 8 epochs): lr in {1e-3, 3e-3} x wd in {5e-4, 5e-2}; frozen
  for all depths. Shared readout on frozen features; head accuracy also reported.
- **R3 no-learning floors**: (a) *sampled*: each layer's 256 filters are random patches
  (nonzero, unit-normalised) of the previous layer's frozen analog code (layer 1: of the
  ON/OFF input); (b) *random*: unit-norm Gaussian filters.
- **R4 label-free local**: winner-only instar per layer (repo rule: winner += lr *
  (mean of won patches - winner), renormalise; minibatch 1000, lr 0.2), initialised from
  the sampled dictionary, trained greedily layer by layer on the frozen analog code of
  the already-learned lower layers: 1 pass of 20k random training images x 50 random
  patch locations (~1M patches) per layer. No tuning.
- For R3/R4 the dictionaries are learned once per seed with all 4 layers; depth D uses
  the first D layers (a deeper layer never changes a shallower one), so the D-ladder is
  a prefix ladder. For R1/R2 every depth is a separately trained network.

### Seeds, selection, reporting
- Seeds 0-2 (dictionary sampling / init / minibatch order / readout order).
- Selection only on validation (seed 0). After freezing, the test set is evaluated for
  seeds 0-2 with the frozen config: IF for R1/R3/R4, analog for R2.
- Per depth: val (seed 0), test mean ± sd (seeds 0-2), params, feature spikes and
  synaptic events per image, train time.

### Predeclared reading / gates
- **Ceiling gap** at depth D = R1(IF) - R4(IF) test mean. "Local closes the gap" iff
  the gap < 1.0 pt; "gap grows with depth" iff gap(D=4) - gap(D=1) >= 1.0 pt.
- **Learning adds over floor** iff R4 - R3-sampled >= 0.5 pt at that depth with all 3
  per-seed paired differences positive; |diff| < 0.5 = "no measurable gain".
- **Depth helps** an arm iff test(D) - test(D-1) >= 0.5 pt.
- **Spike cost**: IF - analog (seed 0, val and test): |diff| < 0.3 = "no measurable cost".
- Budget fallback (predeclared): if wall time runs out, seeds 1-2 are dropped first for the
  deepest R1/R2 depths, and this is stated in the results.

### Protocol amendment A1 (15:58, before any accuracy number was seen)
- The first R1 screening run (D=2, lr 1e-3) produced `loss = nan` from epoch 1: under
  fp16 autocast the cosine-norm epsilon (1e-8) underflowed, giving infinite gradients
  through sqrt / normalize. Fix: in `cos_topk` the two convolutions may run in fp16 but
  their outputs are cast to fp32 before the norm, division, top-k and per-location
  normalisation. The NaN run is discarded (log kept: `outputs/cifar_ref/screen_nan_attempt.log`).
- That run also showed the shared MPS at ~65-100 s per R1 epoch (vs 38 s benchmarked
  alone). To fit the 3.5 h budget, **R1 and R2 train for 4 epochs** (not 8), screening
  included. R1/R2 are therefore *short-budget* references; this caps the ceiling and is
  stated with every result. R1 screening runs encode analog only (val).
- Budget fallback unchanged: seeds 1-2 of R1/R2 run last, by increasing depth.

### Protocol amendment A2 (18:55, ordering only; no config or metric change)
- From ~17:00 the shared machine went into heavy swap (14.3 GB swap, ~13.6 GB used, other
  agents' jobs): R1 D=3 epochs 3-4 took 25 and 62 min (vs 85 s for epochs 1-2). The
  original confirm queue (`run_cifar_ref_confirm.sh`) was stopped after R1 D=3 seed 0 and
  its remainder re-ordered in `run_cifar_ref_confirm2.sh`: R2 D1-4 seed 0, then R3/R4 seeds
  1-2 (IF), then R1 D=4 seed 0, then R1/R2 seeds 1-2 by increasing depth. Configs, code,
  epochs and metrics are unchanged. Per the predeclared budget fallback, whatever R1/R2
  seeds 1-2 cells have not finished when wall time runs out are reported as missing
  (n shown per cell).
- The train-time column of R1/R2 is therefore load-dependent and not comparable across
  cells; epochs-1-2 times are the cleanest indication.

## Results

### Screening (validation only, seed 0, D = 2, 4 epochs, analog features)

Selection metric (primary, predeclared): shared softmax-delta readout val accuracy.

| arm | lr | wd | shared-readout val | own-head val | train s |
|---|---|---|---|---|---|
| R1 bp-wta | 1e-3 | 5e-4 | 58.16 | 57.36 | 391 |
| R1 bp-wta | **3e-3** | 5e-4 | **61.84** | 65.70 | 373 |
| R2 CNN | **1e-3** | **5e-4** | **68.52** | 73.04 | 167 |
| R2 CNN | 1e-3 | 5e-2 | 68.36 | 73.00 | 160 |
| R2 CNN | 3e-3 | 5e-4 | 68.10 | 73.72 | 155 |
| R2 CNN | 3e-3 | 5e-2 | 68.36 | 73.98 | 171 |

Frozen: R1 lr 3e-3, wd 5e-4; R2 lr 1e-3, wd 5e-4 (the four R2 configs are within 0.4 pt,
i.e. inside seed noise; the head would have picked 3e-3 / 5e-2). R1 favoured the upper
edge of its grid, so its 4-epoch ceiling may be slightly under-tuned.
Observation: the shared delta-rule readout is 4-5 pt below the networks' own
Adam-trained heads on the same feature geometry, for both R1 and R2.

### Frozen confirms (test touched only here)

Completed 21:00. **Coverage is incomplete** (see A2 and "Missing" below): R1 and R2 have
seed 0 only (n = 1, no sd), and R1 has no D = 4. R3/R4 have seeds 0-2.
Primary test column: IF (T = 4) for R1/R3/R4, analog for R2 (non-spiking reference).
Shared readout = softmax-delta, lr 0.5, eps 1, batch 128, 20 epochs (fixed, not tuned).
No data augmentation in any arm.

| arm | D | val s0 analog | val s0 IF | test s0 analog | **test IF (R2: analog) mean ± sd (n)** | own-head test (R1/R2, s0) | net params | feature spikes / img (IF) | syn. events / img (IF) | train s (s0) |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 bp same-arch | 1 | 62.28 | 61.88 | 61.64 | **60.96 (n=1)** | 61.92 | 79,370 | 8,851 | 25.7M | 195 |
| R1 bp same-arch | 2 | 61.84 | 60.98 | 61.73 | **61.20 (n=1)** | 65.50 | 710,154 | 11,062 | 46.1M | 373 |
| R1 bp same-arch | 3 | 59.08 | 57.98 | 59.58 | **58.15 (n=1)** | 64.70 | 1,340,938 | 11,603 | 51.2M | 5,398* |
| R1 bp same-arch | 4 | — | — | — | **missing** | — | 1,941,002 | — | — | — |
| R2 std CNN | 1 | 62.50 | n/a | 61.60 | **61.60 (n=1)** | 63.80 | 79,882 | n/a | n/a | 95 |
| R2 std CNN | 2 | 68.52 | n/a | 68.43 | **68.43 (n=1)** | 73.35 | 711,178 | n/a | n/a | 167 |
| R2 std CNN | 3 | 72.44 | n/a | 71.83 | **71.83 (n=1)** | 77.94 | 1,342,474 | n/a | n/a | 151 |
| R2 std CNN | 4 | 74.92 | n/a | 73.93 | **73.93 (n=1)** | 78.67 | 1,943,050 | n/a | n/a | 3,790* |
| R3 random | 1 | 55.20 | 53.44 | 55.81 | **54.27 ± 0.66** | — | 38,400 | 8,824 | 25.7M | 0 |
| R3 random | 2 | 53.30 | 52.44 | 53.98 | **52.72 ± 0.69** | — | 628,224 | 11,039 | 46.1M | 0 |
| R3 random | 3 | 51.36 | 50.74 | 52.30 | **51.01 ± 0.70** | — | 1,218,048 | 11,592 | 51.2M | 0 |
| R3 random | 4 | 50.88 | 50.38 | 51.70 | **50.66 ± 0.71** | — | 1,807,872 | 11,731 | 52.4M | 0 |
| R3 sampled | 1 | 58.18 | 57.68 | 57.47 | **56.85 ± 0.38** | — | 38,400 | 9,046 | 25.7M | 4 |
| R3 sampled | 2 | 56.84 | 56.28 | 56.50 | **56.15 ± 0.16** | — | 628,224 | 11,277 | 46.6M | 4 |
| R3 sampled | 3 | 55.66 | 54.96 | 55.29 | **55.09 ± 0.22** | — | 1,218,048 | 11,830 | 51.7M | 4 |
| R3 sampled | 4 | 55.12 | 54.46 | 55.19 | **54.96 ± 0.06** | — | 1,807,872 | 11,973 | 53.0M | 4 |
| R4 instar | 1 | 59.32 | 58.44 | 58.33 | **57.90 ± 0.14** | — | 38,400 | 9,078 | 25.7M | 76 |
| R4 instar | 2 | 58.10 | 57.72 | 57.61 | **57.27 ± 0.09** | — | 628,224 | 11,290 | 46.6M | 76 |
| R4 instar | 3 | 57.34 | 56.78 | 56.87 | **56.61 ± 0.07** | — | 1,218,048 | 11,847 | 51.7M | 76 |
| R4 instar | 4 | 57.04 | 56.44 | 56.75 | **56.41 ± 0.06** | — | 1,807,872 | 11,991 | 53.0M | 76 |

\* wall time inflated by machine-wide swap (A2); clean epoch times were 40-85 s.
Net params exclude the shared readout (feature_dim x 10: 41k / 82k / 123k / 133k).
R3/R4 train time = all-4-layer dictionary build (seed 0, shared by the prefix ladder);
R1 D=4 params are computed from the architecture, the network was not trained.
Spike / event counts: R1 = train split, R3/R4 = test split, seed 0; they are counts, not
energy. Input spikes ~4,020 / image in every arm.

Files: `docs/experiments/results/team_cifar_reference_ladder_summary.json` (table),
`docs/experiments/results/team_cifar_reference_ladder_rows.json` (every raw row, incl.
screening and per-epoch histories). Logs: `outputs/cifar_ref/{screen,confirm}.log`.

### Missing cells (budget fallback, stated as such)
- R1 D=4 (all seeds); R1 and R2 seeds 1-2 at every depth. The queue was stopped at 21:00
  after the R3/R4 seed 1-2 runs (`run_cifar_ref_confirm2.sh` remainder not run).
  Checkpoints in `outputs/cifar_ref/` let the remaining cells be produced with the same
  commands; nothing about the frozen configs needs to change.

### Gates (predeclared)
- **Learning adds over floor (R4 - R3-sampled, IF test, paired by seed): PASS at every
  depth.** D1 +1.05 (per seed +0.80 / +0.81 / +1.55), D2 +1.12 (+0.97 / +1.06 / +1.34),
  D3 +1.52 (+1.34 / +1.46 / +1.75), D4 +1.45 (+1.43 / +1.35 / +1.57). On CIFAR-10 the
  label-free winner-only instar *does* beat its sampled-patch initialisation, unlike
  MNIST/Fashion. R3-sampled beats R3-random by 2.6-4.3 pt.
- **Ceiling gap R1(IF) - R4(IF)** (R1 n = 1, so seed-0 R4 is used: 57.98 / 57.30 / 56.55):
  D1 2.98, D2 3.90, D3 1.60, D4 not measured. "Local closes the gap" (< 1.0): **FAIL**
  at D1-D3. "Gap grows with depth" (D4 - D1 >= 1.0): **not decidable** (no D4); D3 - D1 =
  -1.4, but the shrink is because R1's *shared-readout* accuracy falls with depth, not
  because R4 improves (see reading 2).
- **Depth helps** (>= +0.5 per step): R2 yes at every step (+6.8, +3.4, +2.1). R1 no
  (+0.2, -3.1 under the shared readout; own head +3.6, -0.8). R3/R4 **no: depth hurts**,
  monotonically and on every seed (R4: -0.63, -0.67, -0.20 mean per step).
- **Spike cost** (IF - analog, seed 0, test / val): R4 -0.35/-0.88, -0.31/-0.38,
  -0.32/-0.56, -0.34/-0.60; R3-sampled -0.29/-0.50, -0.17/-0.56, -0.08/-0.70,
  -0.21/-0.66; R3-random -1.74/-1.76, -1.70/-0.86, -1.66/-0.62, -1.42/-0.50;
  R1 -0.68/-0.40, -0.53/-0.86, -1.43/-1.10. Every cell is a *measurable cost* (|diff| >=
  0.3) except a few R3-sampled test cells. T = 4 IF coding of the inter-layer messages is
  not lossless on CIFAR-10 (it was on MNIST/Fashion input coding); the cost is ~0.3-0.9 pt
  for the learned local dictionaries and up to ~1.7 pt for random filters and for the
  deepest backprop net.

### Reading (honest, with the caveats that bound it)
1. **The architecture, not only the learning rule, caps the local ladder.** Backprop
   through the *same* cosine top-k (k=8) + average-pool architecture (R1) gets only
   61-62 % with the shared readout at D1-D2 and 62-66 % with its own head, while a plain
   BN-ReLU-maxpool CNN of the same widths (R2) reaches 68-74 % (shared readout) / 73-79 %
   (own head) at D2-D4, all with 4 epochs and no augmentation. At D1 the two are equal
   (61.6 vs 61.6). So from D2 on, ~7-13 pt of the distance between local learning and a
   "traditional NN" is attributable to the cosine top-k / avg-pool family itself.
2. **The shared delta-rule readout under-reads deep cosine features.** For R1 the shared
   readout is 0.3 / 3.8 / 5.1 pt below the net's own Adam-trained head at D1 / D2 / D3,
   and its accuracy *falls* from D2 to D3 while the head stays ~65 %. The R3/R4 decline
   with depth (every seed, every step) therefore cannot be attributed to the dictionaries
   alone: adding more concatenated cosine-feature blocks hurts this readout even for
   backprop-trained features. A stronger (but still local) readout is a precondition for
   any depth claim with this readout geometry.
3. **Label-free instar learning beats the floor by ~1-1.5 pt and the gain grows a little
   with depth** (1.05 -> 1.45), but it stays 3-4 pt under the same-architecture backprop
   ceiling at D1-D2 (seed-0 comparison) and 15-18 pt under the standard CNN at D3-D4.
4. Short-budget caveat: R1/R2 trained for 4 epochs (A1) and R1 picked the upper edge of
   its lr grid, so both references are under-trained lower bounds of their ceilings;
   the true ceiling gaps are larger, not smaller.

### Deviations
- A1: R1/R2 4 epochs instead of 8 (wall-time), fp32 cast after the cosine convs.
- A2: queue re-ordered and stopped under machine-wide swap; R1 D=4 and R1/R2 seeds 1-2
  missing; R1/R2 rows are n = 1.
- The ceiling-gap gate uses seed-0 R4 because R1 has only seed 0.
- R2 is reported analog only (predeclared: BN-ReLU activations are unbounded, no IF form).
