# Plan: a brain-like few-label visual learner (vision proof of concept)

Status: **design, not yet run.** No training has been done for this plan. Each phase gets
its own protocol document under `docs/experiments/` (unnumbered `team_brainlike_<phase>_protocol.md`),
which copies the frozen parts of this plan verbatim. Its sha256 is logged as the first line of
the run's progress log, as in earlier team steps. Track: vision only (CIFAR-10). The NLP
track is deferred.

Inputs to this plan:
- `docs/handoff/2026-12-03_team_run/HANDOFF.md` (sections F1-F7 and the step 1-2d updates);
- `docs/experiments/team_cifar_step2d.md`;
- `src/snn/local_std.py`, `src/snn/local_joint.py`, `src/snn/cifar.py`, `src/snn/linear_probe.py`;
- the literature brief for this objective (its sources are cited by arXiv number below).

---

## 1. Goal

The objective is **the most brain-like learner that does well with few labels**. It has
two parts:

1. **Architecture.** A brain-like proof of concept that can compete with a conventional
   deep-learning CNN.
2. **Learning.** Local learning rules that simulate brain-like plasticity, used instead of
   backprop.

**Main gate (whole programme):** at 1 % and at 10 % labels, the brain-like learner beats a
tuned backprop CNN trained on the same labels. The gate is defined exactly in section 6.

**Stretch:** approach a backprop self-supervised (SimCLR-style) encoder with a linear
probe. Literature: about 85 % at 1 % labels and 87 % at 10 % for a ResNet-18
(arXiv:2408.16965, not verified against the SimCLR authors). This plan does not promise
it, because no local method in the literature has reached it.

### 1.1 What "brain-like" means here (checklist, reported for every arm)

| # | Property | Our model | Backprop CNN |
|---|---|---|---|
| B1 | Spiking neurons. Inter-area messages are spike counts from an integrate-and-fire neuron. | yes (deterministic IF, T steps per glimpse) | no |
| B2 | Local plasticity. Each update uses only presynaptic activity, the postsynaptic neuron's own state (including a dendritic input), and at most a few broadcast scalar modulators. | yes | no (global gradient) |
| B3 | No weight transport. Any feedback or retrodiction pathway has its own weights, learned by a local rule. | yes | no |
| B4 | Online in time. Updates use the current glimpse plus a one-glimpse eligibility trace; whole sequences are never stored and nothing is backpropagated through time. | yes | n/a |
| B5 | Label-free learning from active vision. Representations are learned from the image stream plus a saccade efference signal ("same scene / new scene"). Labels are used only by a small readout (P1) or as a neuromodulator (P3). | yes | no (labels drive every weight) |
| B6 | Cortical motifs: a hierarchy of areas, lateral inhibition within an area, top-down feedback (P2), homeostatic gain control. | yes | hierarchy only |

**Declared non-biological conveniences**, shared by every arm and not counted against B1-B6:
- convolutional weight sharing;
- 2×2 max-pooling (a complex-cell proxy);
- minibatch parallel simulation (one batch = many independent viewers);
- deterministic (sigma-delta) IF coding in place of stochastic spikes (F1: Poisson noise
  only costs accuracy);
- no Dale's law;
- per-filter weight normalisation, read as synaptic scaling;
- minibatch statistics for homeostasis and feature standardisation (EMA over batches, read
  as averaging over time), batch-derived negatives (section 3.2), and a per-cell hinge gate
  computed from a 256-channel dot product (a local population / interneuron signal, not a
  single neuron's own quantity).

**Honesty note on B1 (spiking).** With constant drive per glimpse, deterministic IF over
T_g = 4 steps is exactly a 5-level quantised ReLU (rates 0, 0.25, ..., 1), and lateral
inhibition is an instantaneous divisive function. In P1 there are therefore no
within-glimpse temporal dynamics; "many time steps" means G glimpses × T_g steps of a
quantised rate code. Real temporal dynamics (feedback phases) enter only in P2. Every
results document states this.

### 1.2 What "compete" means here

At a matched **label budget**, the brain-like learner's test accuracy is compared with a
**backprop CNN** of comparable size. The CNN gets:
- the same preprocessing (ON/OFF LCN);
- standard augmentation (random crop and flip);
- a small recipe screen;
- early stopping on the same budget-sized validation set.

The comparator is not a deliberately weak baseline. Its strength is reported against
the literature: Lagani et al. 36.8 / 58.0 without augmentation (arXiv:2103.09002), and
WRN-28-2 at 79.7 with 4000 labels (arXiv:1804.09170). An optional stronger reference
(WRN-28-2) is listed in P0. Semi-supervised backprop methods (FixMatch, MixMatch) are
quoted for context only. They are not gate comparators: they are a different class of
method that uses the unlabelled images with backprop.

---

## 2. Data, label budgets and selection hygiene

- **Split:** `snn.cifar.load_split`, unchanged: 45k train / 5k val (the last 500 per
  class) / 10k official test. Preprocessing is `snn.cifar.onoff` (per-image 5×5 LCN, then
  6 ON/OFF channels), unchanged.
- **Unlabelled pool:** all 45k train images. Label-free methods may use them without labels.
- **Label budgets** (per seed s ∈ {0, 1, 2}):
  - B1 = 450 (1 %), B10 = 4500 (10 %), B100 = 45000 (100 %) labelled training images.
  - Each subset is class-balanced (45 / 450 / 4500 per class).
  - The subsets are **nested** (S_1 ⊂ S_10 ⊂ S_100), built by a per-class
    `torch.randperm` from `Generator(10_000 + s)` and taking prefixes.
  - Every arm with the same seed uses the identical subset, so all comparisons are
    **paired by seed**.
- **Budget validation set V_B** (following Oliver et al.'s warning about large labelled
  validation sets):
  - V_1 = 50 images (5 per class), V_10 = 500 (50 per class), V_100 = the full 5k val;
  - drawn nested from the 5k val split with `Generator(20_000 + s)`.
  - The total labels used are therefore 500 / 5000 / 50000, i.e. 1 % / 10 % / 100 % of
    the 50k CIFAR training labels.
- **Two levels of selection, and the declared leak:**
  1. **Per-run choices** (probe λ, the early-stopping step of a backprop run, local
     readout epochs) use **V_B only**. These are the reported test numbers.
  2. **Recipe-level choices** (the P1 rule hyper-parameters, the backprop CNN's lr / wd)
     are screened once, on seed 0, against the **full 5k val**. This is a label leak.
     It is applied **symmetrically** to the backprop baseline and the brain-like arms,
     and it is stated in every results document.
     - As a sensitivity check, test accuracy with λ and early stopping chosen on the full
       5k val is also reported (descriptive).
- **Test set:** touched only by frozen configurations, n = 3 seeds (0, 1, 2). The seed-0
  test may reuse the screen-selected weights (as in step 2d).
- **Statistics:**
  - report mean ± sd over the 3 seeds and the per-seed paired differences;
  - no p-values. Three seeds cannot support them, so the gates use paired-sign plus
    margin rules.

### 2.1 Readouts

- **Logistic probe** (primary for P0 to P2): `snn.linear_probe.logistic_probe`, with two
  predeclared changes:
  1. **λ grid** extended for small training sets: (1, 3e-1, 1e-1, 3e-2, 1e-2, 1e-3, 1e-4),
     fitted from largest to smallest with warm start. If the λ chosen on V_B sits at the
     grid edge, this is flagged, as before.
  2. **Standardisation statistics** (mean / sd) are optionally passed in. For label-free
     encoders they are computed on all 45k unlabelled train features, which is allowed
     because no labels are used. For supervised-local encoders the same convention
     applies; that is also label-free.
- **Features:** every area's pooled output on the **central glimpse** (offset 0, no
  transform, i.e. the original image), IF T = 4, each pooled to `readout_pool`
  (min(4, side) grid), then concatenated:
  - 3 areas × 256 × 16 = 12 288 dimensions;
  - 4 × 4096 for the D4 baselines.
  - Glimpse-averaged features (test-time multi-glimpse) are descriptive only, because
    the backprop baseline gets no test-time augmentation.
- **Local three-factor readout** (P3, and descriptive in P1): a softmax-delta class layer.
  - Update: Δw = η_r · m · (onehot − softmax(f w)) · f^T, where m = 1 on a labelled
    glimpse (a "teacher/attention" neuromodulator) and 0 otherwise.
  - Uses the normalised-LMS step of `local_std` (head_lr / (eps + ||f||²)).
  - Epochs ∈ {20, 100} chosen on V_B.
  - It must come within 1 pt of the logistic probe for the pipeline to be called fully
    local.

---

## 3. Architecture specification

A three-area spiking hierarchy, V1 → V2 → V4/IT. The area block is the step-2A
"standard layer" (`local_std.block_forward`), which is known to cost nothing against
analog (step 2a). Lateral inhibition and per-glimpse dynamics are added to it.

| Area | Input | Synapses | Output map (after 2×2 max-pool) | Readout grid / dims | Predictive grid g_l (P1) |
|---|---|---|---|---|---|
| V1 | ON/OFF glimpse, 6 × 32 × 32, IF-coded | 5×5 conv, 256 filters | 256 × 16 × 16 | 4×4 / 4096 | 4 × 4 |
| V2 | V1 spikes | 3×3 conv, 256 | 256 × 8 × 8 | 4×4 / 4096 | 4 × 4 |
| V4/IT | V2 spikes | 3×3 conv, 256 | 256 × 4 × 4 | 4×4 / 4096 | 2 × 2 |

Width 256 matches every earlier CIFAR ladder. Width scaling (512+, as in SoftHebb or
CLAPP++) is a later lever, not part of the proof of concept.

### 3.1 Neuron model and time

- **Time.** An image is viewed as a sequence of **G glimpses**, each held for **T_g time
  steps**. The defaults are G = 4 and T_g = 4, i.e. 16 steps per image.
  - Areas are evaluated in order within a step-group; there is no explicit conduction
    delay in P1.
  - P2 splits T_g into a feedforward phase and a feedback phase (section 7).
- **Synaptic drive** of channel k at position p: c_k(p) = (W^l ∗ x^l)_k(p), a convolution
  with no bias. x^l is the presynaptic spike rate: spike count / T_g from the area below,
  or the IF-coded ON/OFF input for V1.
- **Homeostatic gain control.** v_k = (c_k − μ_k) / σ_k.
  - μ, σ are running per-channel statistics while learning (EMA 0.9, as `bn_momentum`).
  - After training they are recalibrated on 10k train images and frozen (`calibrate`).
  - Biologically this is intrinsic plasticity or threshold adaptation that keeps each
    neuron in its working range. It uses no labels.
- **Lateral inhibition (default: divisive pool, "LI-div").** A shared inhibitory
  interneuron pool at each retinotopic position p, pooling over a 3×3 neighbourhood and all
  channels:
  - N(p) = mean over channels j and positions q ∈ 3×3(p) of relu(v_j(q));
  - ṽ_k(p) = v_k(p) / (1 + α N(p)), with α = 1.
  - This is shunting (divisive) normalisation, the canonical cortical computation
    (Carandini & Heeger). It is **instantaneous**: it acts within the step-group, not
    one micro-step late. That is deliberate, because delayed inhibition caused co-winner
    collapse in Event-WTA v2 (`team_event_wta_v2.md`).
  - Alternatives screened in P1 stage C: none (ablation); LI-div plus learned
    anti-Hebbian lateral decorrelation (section 4.3).
- **Spiking.** Deterministic IF on the constant drive clamp(ṽ / θ, 0, 1) over T_g steps,
  θ = 2 (`local_std.activation`, mode "if").
  - The membrane is reset to 0.5 at each glimpse onset. This is saccadic suppression,
    and it makes each glimpse's spike count exactly `if_rate`.
  - Rate a = count / T_g ∈ {0, 0.25, …, 1}.
  - Surrogate derivative for learning: ρ'(ṽ) = 1/θ on 0 < ṽ < θ, else 0 (as `local_std`).
- **Pooling.** 2×2 max-pool (complex-cell proxy). Learning routes errors through the
  switches, as `local_weight_grad` does.

### 3.2 Glimpse generation (saccade-like views)

All glimpses are 32×32 windows, so every area keeps a fixed retinotopic size.

- **Γ-sac (saccades only; default).** The image is reflect-padded by 4 px to a 40×40
  canvas.
  - Glimpse t is the window at offset d_t ∈ [−4, 4]² (integer px).
  - d_1 ~ uniform; d_t = clip(d_{t−1} + s_t, −4, 4) with saccade step s_t ~ uniform
    integer in [−3, 3]², a fixational random walk.
  - `onoff` is applied to each glimpse.
- **Γ-rich (saccades plus viewing changes).** Γ-sac, plus per glimpse:
  - *distance / zoom:* crop area ∈ U[0.5, 1] of the canvas window, resized bilinearly to 32;
  - *mirror view:* horizontal flip, p = 0.5, drawn **once per glimpse sequence** (the
    whole sequence is mirrored), not per glimpse. A per-glimpse flip would mirror the
    retinotopic layout between t−1 and t, so the per-cell spatial prediction (grid g_l)
    would compare mismatched cells. Zoom still shifts cell correspondence partly; that is
    tolerated and declared;
  - *illumination:* brightness, contrast and saturation factors each ∈ U[0.6, 1.4].
  - There is no grayscale and no blur. Those are the most "SimCLR" and least ecological
    transforms, and they stay a declared fallback (section 9).
  - Γ-rich exists because CLAPP++ needs SimCLR-style views to reach about 80 %
    (arXiv:2601.21683).
- **Scene change ("new scene" saccade).** Negatives come from the batch. For transition
  t−1 → t of image b, the *different-scene* partner is glimpse t−1 of image π(b), where
  π is a fixed random derangement per minibatch.
  - Every transition is used once with y = +1 (same scene) and once with y = −1 (new
    scene). This is the variance-reduced form of CLAPP's p = 0.5 switch; in an
    unbatched stream it is the previous scene's glimpse.
- **Determinism.** Glimpse parameters come from `Generator(seed · 1000 + epoch)` and the
  batch index. They are drawn on CPU and applied on the device.

---

## 4. Learning rules

Notation for area l and glimpse t:
- x^t: presynaptic rates;
- ṽ^t: inhibited drive;
- y^t: pooled output rates;
- r^t = P_g(y^t): y^t average-pooled to the predictive grid g_l, giving one vector
  r^t_q ∈ R^256 per grid cell q;
- r̂^t = (r^t − m) / s: standardised with running per-feature EMA statistics (momentum
  0.99, as `RunningStats`).

All updates run under `torch.no_grad`. No error crosses an area boundary.

### 4.1 P1: CLAPP-style glimpse-predictive plasticity (label-free)

This adapts Illing et al. (arXiv:2010.08262, Eqs. 6-8) with the 2D spatial dependence of
CLAPP++ (arXiv:2601.21683).

**Dendritic prediction.** A context pathway (lateral / apical dendrites) predicts the
current glimpse's activity from the previous glimpse's activity in the same area:

    π^t_q = W^pred r̂^{t−1}_q          (W^pred ∈ R^{256×256}, shared over cells q)
    u_q   = <r̂^t_q, π^t_q> / 256      (per-cell agreement score)

**Global modulator and local gate.**
- y ∈ {+1, −1} is the **scene signal**: +1 if no scene change happened between t−1 and t
  (fixational saccade), −1 after a scene change.
  - Biological reading: a saccade efference copy or a novelty signal, broadcast as a
    single bit per transition, e.g. by a neuromodulatory nucleus. It carries **no class
    information**.
- The per-cell hinge gate H_q = 1[1 − y·u_q > 0] is computed locally from the cell's own
  agreement. This is the "surprise" gate.
- Third factor: γ_q = y · H_q.

**Feedforward synapses** (forward path, at glimpse t):

    δr̂^t_q     = γ_q · π^t_q / 256                          (dendritic prediction × modulator)
    δy^t       = grid_unpool(δr̂^t / s, side, 256)             (spread over the cell's positions)
    δṽ^t       = max_unpool(δy^t, switches) ⊙ ρ'(ṽ^t)          (postsynaptic eligibility)
    δc^t       = δṽ^t / ((1 + α N^t) σ)                        (own shunt and gain, held constant)
    G_fwd^t    = conv2d_weight(x^t, δc^t) / batch              (post × pre)

**Retrodiction path** (at glimpse t, applied to the stored trace of glimpse t−1). This
is the second term of the CLAPP gradient. It uses a separate retrodiction matrix
W^retro, not W^pred^T:

    δr̂^{t−1}_q = γ_q · W^retro r̂^t_q / 256
    G_ret^t    = conv2d_weight(x^{t−1}, δc^{t−1}(δr̂^{t−1})) / batch

The trace needs x^{t−1}, the switches, ρ'(ṽ^{t−1}) and the shunt from the previous
glimpse. That is a one-glimpse eligibility trace, not a stored sequence.

**Ascent step on the agreement** (descent on the hinge loss), with per-filter
RMS-normalised steps and unit-norm filters as in `local_std` (synaptic scaling):

    ΔW = + η_t · (G_fwd + G_ret) / sqrt(rms_hat)    then   W ← normalize(W) per filter

η_t follows a cosine decay (`local_joint.cosine_eta`).

**Prediction and retrodiction weights** (Hebbian between activity and context, gated by
the same γ; weight decay wd = 2e-3, as KP):

    ΔW^pred  = η_p · mean_{b,q} γ_q r̂^t_q (r̂^{t−1}_q)^T / 256
    ΔW^retro = η_p · mean_{b,q} γ_q r̂^{t−1}_q (r̂^t_q)^T / 256   (= ΔW^pred^T, Kolen-Pollack style)

W^pred and W^retro start from **independent** small random draws (sd 0.01, different
generator seeds) and receive transposed updates plus decay. As in KP, they converge to
transposes without weight transport; starting them at the same draw would be weight
transport at initialisation (and would make the logged alignment trivially 1). Their
alignment (cosine) is logged. The unit test below sets W^retro = W^pred^T explicitly; that
is a test-only configuration.

**Locality audit:**
- every term is a presynaptic quantity × a postsynaptic quantity (ρ', own shunt, own
  gain, dendritic prediction) × γ;
- γ combines one global bit (y) with a local gate;
- no quantity from another area enters an area's update.

**Correctness test (unit test before any run):** in analog mode, with the exact ReLU
derivative in place of the surrogate and N held constant, the summed update
G_fwd + G_ret (with W^retro = W^pred^T) must equal autograd of

    −Σ_q mean_b max(0, 1 − y u_q)

with respect to W, to float64 tolerance 1e-8. This holds when the gradient flows through
both r̂^t and r̂^{t−1}, with stop-gradient at the area input and with the running
statistics as constants. The test is the analogue of step 2d's autograd check.

**Training regime.**
- **Joint (default; brain-like).** All three areas learn on every glimpse, each from its
  own rule. Each area hands its pre-update output to the area above, exactly like
  `local_joint.joint_step`.
- **Greedy (stage-D alternative).** Areas are trained bottom-up and the lower ones frozen
  (`train_greedy_cosine` regime).
  - Its fast path is a **canvas cache**, an extension of `LayerInputCache`: the frozen
    lower stack runs once on the 40×40 reflect-padded canvas and is stored as uint8 spike
    counts (V1 output 256×20×20 = 102 kB per image, 4.6 GB in total; V2 output 1.15 GB).
  - Glimpses are then cropped in feature space at offset d / 2^(l−1). This needs offsets
    on the grid {−4, 0, 4}² (9 fixation points). It is an approximation at window
    borders, because conv zero-padding differs, and that is declared.
  - The fast path is only valid for Γ-sac. Γ-rich greedy runs compute the lower areas on
    the fly.
  - **Confound:** the 9-point fixation grid is a different glimpse distribution from the
    joint arm's random walk, so a greedy-vs-joint difference on the fast path mixes regime
    and view distribution. The stage-D greedy candidate therefore computes the lower areas
    on the fly with the stage-A glimpse generator; the canvas cache is allowed only for a
    descriptive speed-up run.
- **Optional EMA input copy (stage D).** Area l+1 reads an EMA (τ = 0.99) copy of the
  areas below, as in step 2d.
- **Calibration after training:** the frozen μ, σ (and the standardisation of the probe
  features) are computed on **central glimpses**, the same input the readout sees.
- **Initialisation:** the sampled-patch dictionary, `local_std.sampled_dictionary` on the
  P1 block. This keeps continuity with every earlier ladder, so the floor is "sampled
  3-area" (P0).

### 4.2 Default hyper-parameters (frozen unless screened)

| Name | Value | Source / reason |
|---|---|---|
| batch (images) | 128; each contributes G = 4 glimpses and 3 transitions × 2 signs | joint recipe |
| epochs (passes over the 45k images) | 10 in screens and tests | compute (section 8); 40 glimpse passes per area, against 20 image passes per layer for greedy-20 |
| η (filters) | 0.03 (screen {0.01, 0.03, 0.1}) | below KP's 0.1: the frozenhead lesson (RMS step + weak signal erased the dictionary) |
| η_p (pred / retro) | 0.01 | not screened |
| rms_momentum / stat momenta | 0.99 / 0.99 / bn 0.9 | `StdConfig` |
| θ, T_g, α | 2.0, 4, 1.0 | step 2a; LI default |
| predictive grid g_l | (4, 4, 2) ("spatial on"), or (1, 1, 1) ("spatial off") | CLAPP++ 2D dependence |

### 4.3 Competition rule (stage-C option): anti-Hebbian lateral decorrelation

A learned inhibitory lateral matrix M^l (256 × 256, zero diagonal, M ≥ 0) acts at each
position after the divisive pool: ṽ ← ṽ − M a_prev, using the previous step-group's
rates of the same glimpse. Update (Földiák 1990):

    ΔM_jk = η_M ( <a_j a_k>_batch,pos − ρ̄² )    clipped to M ≥ 0

where ρ̄ is the target mean rate. This directly penalises co-activation and is the
designed antidote to co-winner clustering. It costs one extra step-group per glimpse.

### 4.4 Global signals in the whole programme and their biological reading

| Signal | Phase | Dimension | Reading |
|---|---|---|---|
| y (scene same / different) | P1+ | 1 bit per transition | saccade efference copy or novelty (e.g. a neuromodulatory novelty signal) |
| H_q (hinge gate) | P1+ | local per cell | local surprise / prediction-mismatch gate |
| m (labelled-glimpse flag) | P3 readout | 1 bit | attention / teacher neuromodulator (e.g. acetylcholine) |
| class error at the readout | P3 | 10-d, delivered to apical dendrites through learned feedback | dendritic error / burst-multiplexed error (Payeur et al. 2021); not a weight-transported gradient |

---

## 5. Phase P0: label-budget baselines (target: about half a day of compute)

Purpose: fix the comparators for the gates before any brain-like run. No P1 code is
needed, except for the P1 block's sampled floor.

### 5.1 Arms

| Arm | Description | Uses unlabelled 45k? | Budgets | Readout |
|---|---|---|---|---|
| **BP-CNN-aug** (gate comparator) | `LadderNet(kind="cnn", depth ∈ {3, 4})` (R2 architecture: conv + BN + ReLU + max-pool, width 256; head on the concatenated readout of all layers, like the probe), ON/OFF input, AdamW + cosine, **fp32** (the precision of the reused R2-long rows; no fp16 autocast, so the 100 % cell is comparable).

The depth is screened (section 5.3) because the brain-like arm has 3 areas; the comparator must not be handicapped by a fixed depth. Augmentation: random crop (4-px reflect pad) + horizontal flip on the uint8 image before `onoff`. | no | 1 / 10 / 100 % | own head, early stopping on V_B |
| BP-CNN-noaug | Same, without augmentation, at the aug-selected lr / wd. At 100 % the existing R2-long n = 3 (82.74 ± 0.15) is reused, noting that it used the last epoch, not early stopping. | no | 1 / 10 (100 reused) | own head |
| KP-greedy-20 | `train_greedy_cosine(arm="kp")`, D4, step-2B recipe, local heads and filter updates on S_B only. At 100 % the existing 75.65 ± 0.39 is reused. | partly: the sampled init, calibration and probe standardisation use the unlabelled 45k (no labels); every weight update needs labels | 1 / 10 | logistic probe on S_B, λ on V_B |
| Sampled-D4 floor | `sampled_stack` (step-2A sampled_std; no learning) | yes (patch sampling, calibration, standardisation) | 1 / 10 / 100 | probe |
| **Random-3area floor** (new) | The P1 block with unit-norm Gaussian random filters (no data in the filters), 3 areas | yes (calibration, standardisation only) | 1 / 10 / 100 | probe |
| **Sampled-3area floor** (new; P1's floor) | The P1 block (LI-div, IF, T_g = 4) with sampled init, 3 areas | yes | 1 / 10 / 100 | probe |
| BP-WRN-28-2-aug (optional, descriptive) | A stronger conventional reference, same budgets and recipe screen limited to lr | no | 10 % only (seed 0) | own head |

### 5.2 Schedules (fixed step budgets, not epochs)

- BP-CNN:
  - 1 %: 1500 steps (batch 128, reshuffled epochs over S_1), V_1 evaluated every 50 steps;
  - 10 %: 3000 steps, V_10 every 100;
  - 100 %: 7040 steps (= R2-long's 20 epochs), V_100 every 352.
  - Report the test score at the best V_B checkpoint; ties go to the later step.
- KP-greedy-20: per-layer epochs ∈ {20, 200} over S_B (1 %: 80 / 800 steps per layer;
  10 %: 720 / 7200), chosen in the screen. Everything else is frozen at the step-2B values.

### 5.3 Screens (seed 0, recipe level, full 5k val; section 2 leak rule)

- **BP-CNN-aug:** lr ∈ {1e-3, 3e-3} × wd ∈ {5e-4, 5e-2}, at 1 % and at 10 % separately
  (8 runs).
  - Metric: best 5k-val accuracy over the run.
  - Tie rule: within 0.5 pt, keep the R2 recipe (lr 1e-3, wd 5e-4).
  - Then, at the lr / wd winner of each budget, two more candidates (4 runs):
    (i) **depth 3** instead of 4; (ii) **augmentation parity**: crop + flip + the Γ-rich
    zoom and illumination transforms (the same transform family the brain-like arm may
    select in stage A). Same 0.5-pt tie rule, preferring depth 4 and crop + flip.
  - This gives the comparator 6 candidates per budget, against 10 screen runs for P1, so
    the selection-opportunity asymmetry is reduced and stated.
  - 100 % uses the 10 % winner; no extra screen.
- **KP-greedy-20:** epochs ∈ {20, 200} at 1 % and 10 % (4 runs).
  - Metric: 5k-val probe accuracy.
  - Tie (≤ 0.5 pt): keep 20.

### 5.4 Test (n = 3, frozen configurations)

Every arm × budget × seed 0, 1, 2, with the subsets and V_B sets of section 2.
Outputs:
1. the comparator table;
2. the BP-CNN augmentation effect;
3. the sensitivity column (selection on the full 5k val).

### 5.5 P0 sanity checks (audit triggers, not stop rules)

- BP-CNN-aug at 100 % ≥ 82.0. It should match or exceed R2-long's 82.7; if it falls
  short, audit the augmentation code.
- BP-CNN-aug at 1 % within 35-60, and at 10 % within 58-78 (the brief's expected ranges,
  widened). Outside these ranges, audit before P1 gates are read.
- Sampled-3area at 100 % within ±4 pt of sampled-D4's 60.68. Otherwise audit the LI-div
  block.

### 5.6 P0 compute estimate (M5, MPS; to be confirmed by a timing smoke)

**Assumption:** R2 D4 backprop at about 0.15 s per step at batch 128, measured in a
30-step smoke before the queue. If it is above 0.25 s, the budget rule below applies.

| Block | Steps / runs | Estimate |
|---|---|---|
| BP-CNN-aug screen | 6 × 1500 + 6 × 3000 = 27k steps (R2 D4 measured 0.09-0.16 s/step fp32 in the ceiling runs) | ~70 min |
| BP-CNN-aug test | 3 × (1500 + 3000 + 7040) ≈ 34.6k steps | ~87 min |
| BP-CNN-noaug test (1 %, 10 %) | 3 × 4500 = 13.5k steps | ~34 min |
| KP-greedy-20 screen + test | ≤ 4 × 7200 steps per layer at the 10 %/200-epoch worst case; layers 2-4 on `LayerInputCache` (56 / 15 / 4 ms per step) | ~60 min |
| Sampled / random floors (3 architectures × 3 seeds; calibration + 60k-image encode + probes) | 9 | ~45 min |
| Probes on small S_B | many | < 10 min |
| **Total** | | **~5-5.5 h** ("about half a day") |

**Budget rule (predeclared):** if the smoke projects more than 7 h:
1. drop the BP-CNN-noaug 1 %/10 % seeds 1-2 (seed 0 stays, descriptive);
2. then cut the KP 200-epoch screen candidate.

The optional WRN-28-2 cell runs only if time remains. Operational rules from the
handoff: at most two training jobs at once, `torch.set_num_threads(3)`,
`caffeinate -i -w <pid>`, checkpoint every epoch.

---

## 6. Phase P1: label-free glimpse learning plus a small readout (screen under a day)

### 6.1 Questions

- **Q1.** Does a CLAPP-style local rule, driven only by the image stream and the scene
  bit, learn a spiking 3-area representation clearly above the sampled floor?
- **Q2.** With a logistic probe on few labels, does it beat the backprop CNN trained on
  the same labels?

### 6.1a Stage 0: feasibility pilot (before the screen; the first experiment)

Runs after the P1 unit tests pass and after the seed-0 P0-lite cells exist
(BP-CNN-aug at 1 % and 10 % with the R2 recipe; sampled-3area and random-3area floors at
1 / 10 / 100 %; about 30 min).

- **Pilot run:** V1 only (one area), Γ-rich, spatial on, η 0.03, LI-div, 3 epochs, seed 0.
  Probe V1's 4096 features after every epoch on the 5k val: 100 % probe and the 1 %
  screen-subset probe. Same diagnostics as the screen.
- **Reference:** the V1 sampled floor (the first area of sampled-3area) and the V1 random
  floor, same probe.
- **Go:** V1 100 %-probe val ≥ V1 sampled floor + 1.5 pt and rising over epochs, with no
  collapse signal (section 9). One-layer Hebbian learners gain about +7 over random
  filters (SoftHebb 71.1 vs 63.9), so +1.5 over a sampled dictionary is a low bar.
- **No-go:** below that after 3 epochs. Then (1) one retry at η 0.01 with Γ-rich plus
  grayscale and blur; (2) if that also fails, stop P1 before the 10-run screen and go to
  section 9. Cost about 30-40 min per pilot run.
- The pilot is a go/no-go check, not a selection step: nothing in it changes the frozen
  stage-A candidates.

### 6.2 Screen (seed 0; selection on the full 5k val)

- **Primary screen metric:** the mean of two numbers, each averaged over three fixed
  *screen subsets* (subset seeds 100, 101, 102, built by the same procedure as
  the test subsets but never used for a test number):
  - the **1 %-probe val accuracy**;
  - the **10 %-probe val accuracy**.
- In the screen the probe's λ is chosen on the 5k val.
- **Tie-break:** 100 %-probe val accuracy.
- **Tie margin:** 0.5 pt on the primary metric. Within it, keep the candidate earlier in
  the predeclared simplicity order.

| Stage | Runs | Variable(s) | Others at | Simplicity order (ties) |
|---|---|---|---|---|
| A | 4 | spatial ∈ {on, off} × glimpses ∈ {Γ-sac, Γ-rich} | η 0.03, LI-div, joint | spatial on > off; Γ-sac > Γ-rich |
| B | 2 | η ∈ {0.01, 0.1} (0.03 carried from A) | stage-A winner | 0.03 > 0.01 > 0.1 |
| C | 2 | LI ∈ {none, LI-div + anti-Hebbian M} (LI-div carried) | A+B winner | LI-div > none > LI-div+M |
| D | 2 | regime ∈ {greedy (10 epochs per area; canvas cache if Γ-sac), joint + EMA τ 0.99} (plain joint carried) | A+B+C winner | joint > joint+EMA > greedy |
| **Total** | **10** | | | |

- Each winner is frozen in a file (`frozen_P1_<stage>.txt`) by a selection script
  straight after its stage, before the next stage starts.
- Spatial "off" ties on "on" by convention, because CLAPP++ reports +7 for "on". If
  "off" wins by more than the margin, that is reported as a surprise to audit.

**Logged diagnostics (every run, every epoch; used for audits and kill rules, never for
selection):**
- per-area hinge-active fraction (mean H) for y = ±1;
- mean u for positive and for negative transitions;
- participation ratio (effective rank) of r̂ on 2k fixed train images;
- mean pairwise |cosine| between filters, compared with initialisation;
- filter cosine to init;
- fraction of dead channels (rate < 1e-3) and the channel-rate entropy;
- W^pred / W^retro alignment;
- per-area 100 %-probe val at the end (descriptive).

### 6.3 Controls and references (seed 0 unless stated)

| Name | Purpose | n |
|---|---|---|
| Sampled-3area floor | From P0: no learning | 3 |
| **Shuffled-scene control** (y independent of whether the scene changed) | Does the global scene bit matter? This is the analogue of the shuffled-label control. | 1 (val + test) |
| Area-wise probe (V1 only, V1+V2, all) | Does depth pay off for a label-free rule? (F2: earlier label-free rules got worse with depth) | 3 (from the test runs, no extra training) |
| **Random-3area floor** | From P0: random filters, no data in the weights | 3 |
| **BP-SSL reference (required, descriptive)**: the same 3-area net and the same hinge loss, end-to-end autograd through the surrogate, Adam 2e-4, same epochs and glimpses, probed at 1 / 10 / 100 % | Separates "the local rule" from "access to the unlabelled 45k": it is the backprop learner with the same data access. Cost of locality for the self-supervised objective (CLAPP++ reports none for its setting) | 1 (seed 0); seeds 1-2 only if time remains |
| Local three-factor readout (section 2.1) | Fully local pipeline | 3 (cheap, reuses features) |

### 6.4 Test (frozen configuration, n = 3)

- Train seeds 1 and 2 (seed 0 reuses the screen weights).
- Then evaluate the 1 / 10 / 100 % probes per seed on that seed's S_B, with λ on V_B.
- Report every gate quantity, paired with P0 by seed.

### 6.5 Gates (predeclared; "comparator" = BP-CNN-aug, P0, same seed, same S_B)

| Gate | Criterion (test, n = 3) | Role |
|---|---|---|
| **P1-a** representation | 100 %-probe mean ≥ 68.0 (minimum), ≥ 72.0 (pass), ≥ 75.65 (stretch: matches supervised-local greedy-20); and ≥ sampled-3area + 5.0 | quality of label-free learning |
| **P1-b** 1 % labels | mean paired (P1 − comparator) ≥ +3.0, and > 0 on all 3 seeds; and mean ≥ KP-greedy-20 at 1 %; **and mean paired (P1 − sampled-3area at 1 %) ≥ +3.0** | first half of the main gate |
| **P1-c** 10 % labels | PASS: mean paired difference ≥ +1.0 and > 0 on all 3 seeds; **and P1 − sampled-3area at 10 % ≥ +3.0**. TIE ("matches backprop"): −1.0 < mean < +1.0 (reported, not a pass) | second half of the main gate |
| Main gate (P1 level) | P1-b PASS and P1-c PASS | programme objective |
| Stretch | 1 %-probe mean ≥ 60.0 | |
| Control | shuffled-scene control ≤ P1 seed 0 − 3 on the 100 % probe (val) | the modulator is causal |
| Local pipeline | P1-b re-evaluated with the local three-factor readout in place of the L-BFGS probe | required before calling the few-label result "fully local" |

Why the floor terms in P1-b / P1-c: an untrained sampled-patch dictionary plus a probe
(Coates & Ng style) may already beat a supervised CNN at 450 labels. Without the floor
terms the main gate could pass with no learning at all, so it would not test the rule.

**Kill and fallback criterion:**
- If the best screen candidate's 100 %-probe val is **below 65** after stages A-B (with
  spatial on and Γ-rich both tried), or below sampled-3area + 2, the glimpse rule is not
  learning beyond the floor. Stop P1 testing and go to the fallbacks in section 9.
- Literature prior (stated before data): 1 % is where label-free pretraining usually
  wins, and 10 % is where it usually stops winning (Lagani et al.). P1-c failing
  is expected and motivates P3.

### 6.6 P1 compute estimate

- **Reference:** the step-2B/2d joint epoch is ~70 s at batch 128 for 4 layers × 45k
  forwards plus local updates, i.e. ~0.2 s per step of 128.
- **Per glimpse:**
  - V1-V3 hold ~96 % of the D4 MACs (V2's 3×3 at 16×16 dominates);
  - the forward and retrodiction terms use **different presynaptic inputs** (x^t and
    x^{t−1}), so they need two `conv2d_weight` calls per area per transition (the
    positive and negative pairs sum into each call), against one in the joint recipe;
  - glimpse generation (Γ-rich resize, `onoff` per glimpse) adds work on the device;
  - W^pred is small.
  - So one glimpse costs about 1.5-2 joint-recipe samples (the EMA joint step was already
    1.5× plain joint: 106 vs 70 s per epoch).
- **Per epoch** (45k × G = 4 = 180k glimpses): ~4 × 1.5-2 × 70 s ≈ **7-9 min**. 10 epochs
  ≈ **70-95 min**.
- **Probes:** encoding 60k images plus 7-λ L-BFGS on 45k × 12 288, plus the small-budget
  probes, ≈ 10 min.

| Block | Runs | Estimate |
|---|---|---|
| Stage-0 pilot(s) | 1-2 × V1-only, 3 epochs | ~0.5-1.3 h |
| Stage A-D screen | 10 × ~80-105 min | **~13-17.5 h** |
| Greedy stage-D run | V1 ~12 min (V1 only), V2 ~31 min and V4 ~8 min on the canvas cache | ~50 min (in the total above) |
| Anti-Hebbian M run | +1 step-group per glimpse, ~+25 % | in the total above |
| Shuffled-scene control | 1 | ~1 h |
| Test seeds 1-2 | 2 | ~2 h |
| BP-SSL reference (required, seed 0) | 1 | ~2-2.5 h (autograd ~1.5× local) |
| **Total P1** | | **~20-26 h** (the smoke decides; budget rules below) |

**Budget rule (predeclared):**
- A 30-step timing smoke for every stage-A configuration runs first.
- If the projected screen exceeds 20 h, screen epochs drop from 10 to 6 for all
  candidates. The tests use the screen's epoch count.
- If it exceeds 30 h, stage C drops to the "none" ablation only, and stage D drops to
  greedy only.

---

## 7. Later phases (outlines; full protocols after P1)

### P2: top-down feedback (V4 → V2 → V1)

- **Mechanism (default):** learned direct apical feedback, the evidence-backed form
  (CLAPP++DFB: +0.1 to +0.7).
  - Each glimpse's T_g = 4 splits into a feedforward phase (steps 1-2) and a feedback
    phase (steps 3-4, or T_g = 6 with 3 + 3).
  - In the feedback phase the drive is gain-modulated (apical amplification):

        ṽ^l ← ṽ^l · (1 + κ · tanh(F^l ∗ up(y^{l+1})))

    with κ = 0.5, F^l a 1×1 conv after retinotopic upsampling.
- **Learning of F:** local and Hebbian, gated by the same γ as the area's CLAPP update
  (DFB-style): ΔF^l ∝ γ · (apical-site agreement) · y^{l+1}.
- **Comparison arm:** a predictive-coding variant. F predicts the lower area's activity,
  and only the residual is passed up, with ≤ 4 inference steps. This is expected to be
  fragile: naive CLAPP + PC reached 46.5 on CIFAR-10 in the CLAPP++ paper, and PC
  degrades beyond about depth 7.
- **Key questions:**
  1. Does feedback improve few-label accuracy over a **no-feedback ablation matched in
     time steps**?
  2. Does it make V1/V2 features more linearly decodable?
- **Gate:** +1.0 pt mean paired at 1 % or at 10 % over the P1 frozen config (same T_g), with
  no regression > 0.5 at 100 %. Kill if the PC arm falls below P1 − 3 and DFB is
  within ±0.5.

### P3: labels as a neuromodulatory three-factor signal

- **Mechanism:** mixed objective. Every area keeps the label-free CLAPP update on every
  glimpse. On the labelled glimpses (1 % or 10 % of images; m = 1), each area also
  receives a **class-error signal** at its apical dendrite.
  - The signal is the readout's softmax-delta error, sent through learned KP feedback
    B^l. This is the F4 mechanism, re-read as a dendritic error.
  - The update is three-factor: pre × post-eligibility × (B^l e).
  - Optional burst-multiplexed form (Payeur et al. 2021): the error is carried as
    burst-probability changes.
  - Weighting: ΔW = ΔW_CLAPP + λ_s ΔW_sup, with λ_s ∈ {0.1, 0.3, 1} screened (per-filter
    RMS normalisation of the sum).
  - Readout: the local three-factor readout (section 2.1), with the logistic probe as a
    reference.
- **Comparison arms:**
  - a scalar reward-prediction-error variant: δ = r − r̂ broadcast globally × Hebbian
    eligibility. This is the most biological and is expected to be weak;
  - P1 + probe (label-free only).
- **Key questions:**
  1. Does sparse label modulation on top of label-free learning win at 10 %, where probe
     readout alone is expected to lose?
  2. Does it hurt at 1 % (overfitting 450 labels)?
- **Gate (main):** at 1 % AND 10 %, P3 beats BP-CNN-aug by the P1-b / P1-c rules. In
  addition, P3 ≥ P1 + 1.0 at 10 %, and the local readout is within 1 pt of the probe.

---

## 8. Compute summary (single Apple M5, MPS, 24 GB)

| Phase | Wall estimate | Notes |
|---|---|---|
| P0 | ~4.5 h | about half a day; backprop step time measured first |
| P1 stage-0 pilot | ~0.5-1.3 h | go / no-go before the screen |
| P1 screen | ~13-17.5 h | 10 runs × 10 epochs; cut to 6 epochs if the smoke projects > 20 h |
| P1 controls + test | ~5-7 h | includes the required BP-SSL seed-0 reference |
| P2, P3 | ~1 day each | protocols written after P1 |

- At most two training jobs at once. Two concurrent jobs are only allowed if both fit in
  memory: the greedy canvas cache needs 4.6 GB.
- Everything is checkpointed every epoch and resumable.
- Remember thermal sleep (`pmset -g log`).

---

## 9. Risks and fallbacks

| Risk | Signal (from the logged diagnostics) | Fallback (in order) |
|---|---|---|
| **Collapse in contrastive Hebbian learning** (representational or dimensional collapse: all glimpses map to one subspace) | participation ratio falls below half its init value; positive and negative u converge; H stuck at 1 for both signs | (1) more negatives: 3 derangements per transition; (2) stage-C anti-Hebbian decorrelation; (3) lower η; (4) EMA target for the context r̂^{t−1} (BYOL-like slow pathway) |
| **Co-winner collapse under lateral inhibition** (seen in Event-WTA v2: delayed inhibition, so near-identical units fire together and move together; exp 026's total collapse) | mean pairwise filter \|cos\| rises > 0.1 above init; channel-rate entropy drops; dead channels > 10 % | LI is instantaneous divisive by design. If the signal still appears: (1) the anti-Hebbian M; (2) per-sample gating of updates to the top-k co-active channels; (3) LI "none" (stage C tests it anyway) |
| **RMS-normalised step erases the sampled dictionary under a weak signal** (frozenhead, step 2d) | filter cosine to init < 0.05 while the probe falls below the floor | η 0.01 is in stage B; fallback is an un-normalised SGD step with unit-norm filters |
| **Hinge saturation** (no learning once margins hold) | hinge-active fraction < 5 % early in training | raise the margin (1 → 2) or use a softplus gate (declared deviation) |
| **Label-free gap growing with depth** (F2) | V4 probe < V2 probe | report it; P2 feedback and P3 modulation target exactly this; fallback POC with 2 areas |
| **Missing 2D spatial term or too-weak views** (CLAPP++: −7 pt without the spatial term) | stage A shows Γ-sac ≪ Γ-rich | adopt Γ-rich; if still < 65, add grayscale and blur (declared, less ecological) |
| **Weak-baseline accusation** | BP-CNN-aug outside the sanity ranges | screen wider; run the optional WRN-28-2 cell and report the gap to it |
| **Noisy tiny validation** (V_1 = 50 images) | the probe λ jumps between grid edges | report both V_B- and 5k-selected numbers; the gate uses V_B (realistic), as predeclared |
| **Compute overrun or thermal stalls** | the smoke projection | the predeclared budget rules; checkpoint and resume |
| **Batch negatives are not a stream** | — | declared as equivalent to a stream with a scene change; an unbatched-stream check (batch 1, 1k steps) confirms that the update is identical in expectation (unit test) |

---

## 10. Implementation outline (for the coder; nothing written yet)

- `src/snn/brainlike.py`:
  - glimpse generator (Γ-sac, Γ-rich, derangement);
  - P1 block (LI-div, per-glimpse IF reset);
  - CLAPP area state (W, W^pred, W^retro, running statistics, RMS, one-glimpse trace);
  - joint and greedy regimes, the canvas cache, diagnostics.
  - Reuses `block_forward`-style code, `local_weight_grad`, `grid_unpool`, `RunningStats`,
    `sampled_dictionary`, `calibrate`.
- `src/snn/label_budget.py`: nested class-balanced S_B and V_B; probe wrapper with the
  extended λ grid and external standardisation (a backwards-compatible change to
  `linear_probe.logistic_probe`).
- `src/snn/bp_budget.py`: BP-CNN with augmentation, step budgets and V_B early stopping
  (extends `cifar_ladder.train_backprop` without changing its default behaviour).
- `scripts/run_brainlike_p0.py`, `run_brainlike_p1.py`, `select_brainlike.py`,
  `summarise_brainlike.py`, queue shell scripts.
- `tests/test_brainlike.py`:
  - CLAPP update = autograd (section 4.1);
  - W^retro = W^pred^T under equal init;
  - glimpse determinism;
  - canvas-cache crop equals direct compute away from window borders;
  - S_B / V_B balance, nesting and disjointness from val/test;
  - the probe's λ grid and external standardisation reduce to the old behaviour with
    defaults.
- Results go to `docs/experiments/results/team_brainlike_<phase>/`. Docs use
  repo-relative paths with no dates or clock times. Progress logs keep elapsed time
  only.

---

## 11. Critique and changes (adversarial review of this plan)

Verdict: **READY with changes.** The changes below are already applied in the sections
named. Items marked "open" are risks the plan keeps, stated so that nobody reads more into
a result than it supports.

### 11.1 Changes applied

1. **The main gate could pass with no learning (sections 6.5, 5.1).** An untrained
   sampled-patch dictionary plus a linear probe may already beat a supervised CNN trained on
   450 images. P1-b and P1-c now also require P1 ≥ sampled-3area + 3.0 pt (paired) at the
   same budget. A **random-3area floor** (Gaussian filters) was added to P0 and to the P1
   controls, as the handoff's control list asks.
2. **"Beats" at 10 % was a noise-level criterion (section 6.5).** "Mean > 0 on 2 of 3
   seeds" would pass at +0.1 pt. PASS is now ≥ +1.0 mean and > 0 on all 3 seeds, the same
   sign rule as P1-b. −1 < mean < +1 is reported as TIE ("matches backprop"), not as a pass.
3. **Hidden weight transport at initialisation (section 4.1).** W^pred and W^retro started
   from the same draw and received exactly transposed updates and decay. They would then be
   exact transposes forever: weight transport by construction, with a trivially perfect
   logged alignment. They now start from independent draws, as in Kolen-Pollack. The
   identity W^retro = W^pred^T is used only in the autograd unit test.
4. **Augmentation parity (section 5.3).** The brain-like arm may select Γ-rich (zoom and
   illumination), while the comparator had only crop + flip. The BP-CNN screen now includes
   a candidate with the same transform family.
5. **Architecture parity (sections 5.1, 5.3).** The comparator was fixed at D4 against 3
   brain-like areas. Depth 3 is now a screen candidate. The CNN head already reads the
   concatenated multi-layer readout, so the readout geometry is matched.
6. **Precision mismatch (section 5.1).** The plan said fp16 autocast, but the reused R2-long
   rows ran in fp32. BP-CNN now runs in fp32, so the 100 % cell is comparable.
7. **The data-access confound needs a required control (section 6.3).** The brain-like arm
   uses the unlabelled 45k and the comparator does not. That asymmetry is the point of the
   claim, but a result must still separate "local rule" from "unlabelled data". The BP-SSL
   reference (same net, same loss, same views, end-to-end backprop) is now required at
   seed 0 for all three budgets. It is descriptive, not a gate.
8. **Per-glimpse flip breaks the spatial term (section 3.2).** Mirroring between t−1 and t
   makes cell q's prediction target the mirrored cell. Flip is now drawn once per glimpse
   sequence.
9. **Stage-D greedy confound (section 4.1).** The canvas-cache fast path forces a 9-point
   fixation grid, a different view distribution from the joint arm. The stage-D greedy
   candidate now computes the lower areas on the fly.
10. **Calibration input made explicit (section 4.1).** μ, σ and the probe standardisation
    use central glimpses, the readout's input.
11. **Brain-like honesty (section 1.1).** The added disclosures:
    - deterministic IF with constant drive is a 5-level quantised ReLU, so P1 has no
      within-glimpse dynamics;
    - batch statistics and batch negatives are conveniences;
    - the hinge gate is a 256-channel population signal.
    None of these is backprop, but none of them should be sold as more biological than
    it is.
12. **The local readout is now a reported check on the few-label claim (section 6.5).** The
    headline few-label number uses a full-batch L-BFGS probe with λ selection. That is a
    single-layer delta rule, not backprop through layers, but it is neither online nor
    three-factor. "Fully local" requires P1-b to hold with the local three-factor readout.
13. **The compute estimate was optimistic (sections 5.6, 6.6, 8).** The forward and
    retrodiction terms correlate different inputs (x^t and x^{t−1}), so there are two
    `conv2d_weight` calls per area per transition, not one. Γ-rich glimpse generation also
    costs device time, and the step-2d EMA joint epoch was 106 s, not 70. The P1 screen is
    re-estimated at ~13-17.5 h, not 9.5, and P1 in total at ~20-26 h. The existing budget
    rule (6 epochs above 20 h) will probably fire; that is acceptable, and the timing smoke
    decides. P0 is re-estimated at ~5-5.5 h with the added candidates and floors. The
    measured R2 D4 step time (0.09-0.16 s fp32) supports the 0.15 s assumption.
14. **A cheap go / no-go before the 10-run screen (new section 6.1a).** The old kill rule
    fired only after stages A-B, about 8 h of compute. A V1-only, 3-epoch pilot now comes
    first and must show ≥ +1.5 pt over the V1 sampled floor.

### 11.2 Open risks (kept, stated)

- **P1 is unlikely to reach the literature ceiling at this scale.** The literature
  ceiling for label-free local learning, about 80 %, comes from analog networks 2-6× wider,
  trained for about 300 epochs with SimCLR-style augmentation. Here we have a spiking,
  3-area, 256-wide network trained for 6-10 epochs. Original patch CLAPP reached only 73.6
  on STL-10, after about 4 GPU-days. A realistic prior for the P1 100 % probe is the mid-60s
  to around 70. P1-a's 68 minimum is therefore a real test, not a formality. The 1 % gate is
  the plausible win; the 10 % gate is not, as the plan already says, and it motivates P3.
- **Γ-sac positives are nearly trivial.** Consecutive Γ-sac windows share at least 29 of
  32 pixel columns and rows. A batch negative is a different image, so low-level statistics
  solve the task, and the hinge may saturate before any semantic features form. Per-image
  LCN removes some of the luminance and contrast shortcut, but not texture or colour
  layout. Expect Γ-rich to win stage A. The tie order still prefers Γ-sac (more
  ecological), but only within 0.5 pt.
- **Selection asymmetry.** P1 gets 10 screen candidates and the comparator 6, both selected
  on the full 5k val. The seed-1/2 test limits the bias, and the asymmetry is declared.
- **Negatives drawn from the batch are not a single viewer's stream.** Each transition is
  used both as "same" and as "new scene" (the variance-reduced form). That is declared.
  The unit test only shows the expectation matches; it does not make one viewer's
  experience biological.
- **V_1 is 50 images.** λ and early stopping at 1 % are noisy for every arm. The noise is
  symmetric across arms, and the 5k-val sensitivity column is reported.

### 11.3 Recommended first experiment

In this order. The steps before the pilot need about 1 h of compute plus implementation.

1. **Unit tests.** The CLAPP update must equal autograd of the per-area hinge loss. Also
   test independent W^retro initialisation and S_B / V_B nesting.
2. **P0-lite at seed 0.**
   - BP-CNN-aug D4 at 1 % and 10 % with the R2 recipe.
   - Sampled-3area and random-3area floors at 1 / 10 / 100 %.
   - This places the gate relative to no-learning features. If sampled-3area already beats
     BP-CNN-aug at 1 % by 3 pt or more, the floor terms of P1-b carry the gate. That is
     the expected case.
3. **Stage-0 V1-only pilot** (section 6.1a): Γ-rich, spatial on, 3 epochs, per-epoch probe
   against the V1 sampled floor, with collapse and hinge diagnostics. This single
   30-40 min run decides whether the 10-run screen is worth roughly 15 h.
