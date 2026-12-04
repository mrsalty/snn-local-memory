# Team experiment — CIFAR-10 layer-local supervised ladder (Kolen-Pollack three-factor)

Date: 3 December 2026. Owner: local-learning engineer (3-agent team; a reference
engineer builds the backprop / no-learning / label-free ladders on the same spec).
Status: **complete for KP, sampled, DFA and shuffled-label KP (seeds 0–2, D=1–4); exact arm n=2**. Results are appended below the protocol.

The "Predeclared protocol" section was written before any code in this experiment
touched CIFAR-10 data. Only the Fashion-MNIST wiring check (a development run, not a
result) had been run when it was written.

## Question

Label-free local rules add about 0 over sampled data patches (team conv2 stack, theory
probe). Is the missing ingredient a **vector, aligned, label-derived error signal per
layer**? Concretely: does a three-factor rule (presynaptic trace × winner gate × fed-back
head error) with **Kolen-Pollack** learned feedback (no weight transport) (a) beat
sampled patches, (b) recover most of the headroom of the exact one-layer gradient, and
(c) keep its gap to backprop from blowing up as depth grows from 1 to 4?

## Predeclared protocol

### Shared CIFAR-10 spec (shared team code, copied verbatim)

`src/snn/cifar.py` and `src/snn/cifar_ladder.py` are verbatim copies of the reference
engineer's files (`wf_b9cd5bc3-f55-1`, copied 15:4x CET; `cifar_ladder.py` md5
6efa3654ff2cf709761e97777b3985a3). My first draft of `cifar.py` was replaced by theirs
before any CIFAR data existed, so that data handling, forward pass, IF coding, sampled
initialisation and readout are the *same code* in both ladders. See
`team_cifar_reference_ladder.md` (their worktree) for the full spec; in short:

- Split: last 500 per class of the 50k training images = 5k validation; 45k train;
  official 10k test only in frozen confirms. **No data augmentation.**
- Input: per-image, per-colour-channel 5×5 LCN (eps 10/255), ON = clip(3z,0,1),
  OFF = clip(−3z,0,1) → **6 channels**. (LCN, not ZCA.)
- Architecture D ∈ {1..4}: L1 5×5, L2–L4 3×3, width 256, stride 1, same padding,
  cosine top-k evidence **k = 8**, per-location unit norm, 2×2 **average** pooling.
- IF coding (T = 4, v0 = 0.5, subtractive reset) of the input probabilities and of each
  layer's post-top-k activity; the layer integrates its full window (layer-sequential);
  message = 2×2 average of spike rates. Screening: analog.
- Readout (all arms/depths): every layer's post-pool map average-pooled to min(4, side)
  grid, concatenated over layers 1..D (4096 / 8192 / 12288 / 13312 features);
  train-standardised; repo softmax-delta rule **lr 0.5, eps 1, batch 128, 20 epochs**,
  zero init (`softmax_delta_readout`).
- Reported per depth: val (seed 0), test (seeds 0–2 mean ± sd), conv params, readout
  params, input/layer spikes per image, synaptic events per image (dense fan-out
  `presynaptic spikes × 256 × kernel area`; no energy claim), training time.
- Sampled initialisation / sampled control = the shared `learn_layer(rule="sampled")`
  (random non-empty patches of the frozen *analog* code below), so my sampled arm is the
  reference engineer's R3-sampled.

### Local learning (the KP three-factor rule, `src/snn/local_ladder.py`)

**Greedy bottom-up**: layer l is initialised from 256 random non-empty patches of its
input (the frozen stack below it, on training images; this *is* the sampled control),
trained, frozen; then layer l+1. Because training is greedy, the D=4 ladder's first d
layers are exactly the D=d ladder, so one D=4 build gives all four depths.

Per layer, for **2 epochs** over the 45k training images, batch 128:

1. Forward the batch through the frozen lower layers and this layer (same coding mode as
   evaluation).
2. Local head on this layer's message pooled to ≤4×4 (`readout_pool`; F = 256·16
   features, 256·4 at L4), features standardised with running EMA statistics (momentum 0.99). Head `H`
   (F×10, zero init) trained by the normalised softmax-delta rule, lr 32, eps 1, plus
   weight decay **2e-3 per step**; error `e = softmax(z) − onehot`.
3. Feedback `B` (10×F), init N(0, 0.01²).
   - **KP**: `B ← (1 − wd) B + ΔHᵀ` with exactly the head's delta update ΔH. No weight
     transport; the shared decay makes B → Hᵀ.
   - **DFA control**: B fixed random (same init).
   - **Shuffled-label KP control**: KP with a fixed random permutation of training
     labels (readout uses true labels).
4. Fed-back error per cell `d = (B e)` spread uniformly over every location of its
   grid cell and 2×2 pooling window (fixed spatial wiring; IF quantisation treated as
   identity).
5. Three-factor update of filter i: `ΔW_i ∝ −Σ_{b,loc} gate_i · (d_i − u_i⟨u,d⟩)/‖a‖ ·
   patch/‖patch‖` (gate = top-k membership; `u⟨u,d⟩` and ‖a‖ = local derivative of the
   per-location normalisation; patch/‖patch‖ = the presynaptic trace seen by the
   cosine). The (k+1)-th-unit term of the evidence derivative is dropped. Check: with
   B = Hᵀ this update has cosine 0.97 with the autograd gradient (gradcheck, random
   inputs).
6. Per-filter step normalisation: the filter's batch update is divided by the running
   RMS (momentum 0.99, bias-corrected) of its own update norm; step `eta` decays
   linearly to 0 over the layer's training; filter renormalised to unit norm.

**Exact ceiling (D=1 only)**: the same forward (analog) and local head objective
(cross-entropy of a linear head with bias on running-standardised features), autograd
through the cosine/top-k/normalisation, Adam on (W, H, b), 2 epochs, batch 128, linear
lr decay, W renormalised each step. Its features go through the same readout.

### Screening (CIFAR validation, seed 0, analog)

Grids revised after the Fashion wiring check (below), before CIFAR was loaded: on
Fashion the best KP eta was the top of the first grid and the exact ceiling at Adam 1e-3
barely moved its filters, so both grids were shifted up.

1. D=1: KP eta ∈ {0.01, 0.03, 0.1}; exact Adam lr ∈ {1e-3, 3e-3, 1e-2}; sampled.
   Freeze the KP eta and the exact lr with the highest val accuracy (ties within 0.1
   → the smaller value). Automated in `scripts/run_local_ladder.sh`.
2. Frozen KP (analog) and sampled, greedy D=4 build, seed 0: val and test at D=1..4
   (the analog confirm for seed 0). No selection happens at this stage (one eta for all
   layers, fixed before).

### Frozen confirms (test)

Trained with **IF coding at T=4**, encoded with IF (primary) and analog (same weights,
to report the coding cost), seeds 0, 1, 2. Order (budget fallback = drop from the end):
(a) KP to D=4, sampled to D=4, exact D=1, seeds 0–2; (b) DFA and shuffled KP to D=4,
seeds 0–2.

### Gates (predeclared; on test means over seeds 0–2, IF)

- **G1 (headroom)**: at D=1, `(KP − sampled) / (exact − sampled) ≥ 0.5`.
- **G2 (depth)**: `gap(D) = R1_ref(D) − KP(D)`, with R1 the reference engineer's
  backprop ladder on the same spec; pass iff `gap(4) ≤ 2 × gap(1)`. If the reference
  numbers are not available when this doc is finalised, G2 is reported as pending,
  with the KP ladder's own numbers.
- Sanity (not a gate): KP should beat DFA and shuffled KP by more than the seed sd;
  otherwise the label-derived *aligned* signal is not what helps.

### Wiring check (Fashion-MNIST, development only)

Same code with 1-channel input (2 ON/OFF channels), 28×28 → 14×14, 54k/6k split (last
600 per class), D=1, analog, seed 0, validation only: KP should beat sampled patches.

## Results

### Fashion-MNIST wiring check (development; val, seed 0, analog, D=1, 54k/6k)

Shared readout (lr 0.5); grey image replicated to 3 channels and zero-padded to 32×32 so
the CIFAR code runs unchanged; 2 epochs ≈ 100 s per learned arm.

| arm | val % | head train acc (last epoch) | B·Hᵀ cosine | mean filter cos to init |
|---|---|---|---|---|
| sampled | 88.15 | – | – | 1 |
| KP eta 0.01 | 88.87 | 90.7 | 0.94 | 0.97 |
| KP eta 0.03 | **89.45** | 91.0 | 0.94 | 0.88 |
| exact (Adam 1e-3) | 89.00 | 93.9 | – | 0.98 |

KP beats sampled patches (+0.7 / +1.3): the rule is wired correctly. KP feedback aligns
with the head (cosine 0.94) without transport. The exact arm at Adam 1e-3 is not yet a
ceiling (its filters barely move), which is why the CIFAR grids were shifted up.

### CIFAR-10 screening (val, seed 0, analog, D=1; predeclared selection)

| arm | setting | val % |
|---|---|---|
| sampled | – | 58.18 |
| KP | eta 0.01 / 0.03 / **0.1** | 60.38 / 62.44 / **63.24** |
| exact (Adam) | lr 1e-3 / **3e-3** / 1e-2 | 60.96 / **61.42** / 59.66 |

Frozen: KP eta 0.1, exact lr 3e-3 (`runs/cifar/frozen.txt`). KP's best eta is the top
edge of its grid, so KP may be slightly under-tuned (it was not extended: no reselection
after seeing data).

### Frozen confirms (IF-trained, T=4; IF primary, analog encoding of the same weights)

Status at write-up (3 Dec 2026, 19:55 CET): **incomplete**. The host laptop went into
sleep / dark-wake thermal sleep from about 16:50 to 18:50 and again repeatedly after
19:18, so the background pipeline got CPU only in short wake windows. Completed: KP and
sampled seed 0 (D=1..4), KP seed 1 (D=1..4), sampled seed 1 (D=1, 2), exact seed 0.
Still pending (the pipeline is left running in the predeclared order and appends to
`runs/cifar/`): sampled seed 1 D=3–4, exact seeds 1–2, KP/sampled seed 2, and **all of
confirms (b): DFA and shuffled-label KP**. Train times below are seed 0 only (seed 1 timings include the sleep).

| arm | D | val s0 IF | test IF mean ± sd (n) | test analog-enc mean ± sd | IF − analog | feature spikes/img | syn. events/img | conv params | readout params | train s (s0, to D) |
|---|---|---|---|---|---|---|---|---|---|---|
| exact | 1 | 61.02 | 60.69 (1) | 61.24 (1) | −0.55 | 8980 | 2.57e7 | 38,400 | 40,960 | 118 |
| KP | 1 | 62.84 | 62.58 ± 0.14 (2) | 63.21 ± 0.18 | −0.63 | 8971 | 2.57e7 | 38,400 | 40,960 | 240 |
| KP | 2 | 66.84 | 66.04 ± 0.08 (2) | 66.76 ± 0.11 | −0.72 | 11211 | 4.64e7 | 628,224 | 81,920 | 444 |
| KP | 3 | 69.26 | 68.92 ± 0.44 (2) | 69.46 ± 0.11 | −0.54 | 11771 | 5.16e7 | 1,218,048 | 122,880 | 606 |
| KP | 4 | 71.00 | 70.78 ± 0.21 (2) | 71.31 ± 0.06 | −0.53 | 11911 | 5.29e7 | 1,807,872 | 133,120 | 769 |
| sampled | 1 | 57.68 | 57.05 ± 0.18 (2) | 57.47 (1) | −0.29 | 9045 | 2.57e7 | 38,400 | 40,960 | 0 |
| sampled | 2 | 56.28 | 56.22 ± 0.16 (2) | 56.50 (1) | −0.17 | 11276 | 4.66e7 | 628,224 | 81,920 | 0 |
| sampled | 3 | 54.96 | 55.21 (1) | 55.29 (1) | −0.08 | 11829 | 5.17e7 | 1,218,048 | 122,880 | 0 |
| sampled | 4 | 54.46 | 54.98 (1) | 55.19 (1) | −0.21 | 11972 | 5.30e7 | 1,807,872 | 133,120 | 0 |

Input spikes ≈ 4022 per image (IF). Synaptic events = dense fan-out count, not energy.
Analog seed-0 screening build (`s2_analog_seed0.json`) agrees: KP val 63.24 / 66.70 /
69.52 / 71.50, test 62.89 / 67.07 / 69.79 / 71.59. KP's feedback aligns without
transport: B·Hᵀ cosine 0.92 / 0.93 / 0.94 / 0.99 at layers 1–4; filters move far from
the sampled init (mean cosine to init 0.71 / 0.38 / 0.40 / 0.36).

### Gates

**G1 (headroom at D=1)**: (KP − sampled)/(exact − sampled) = (62.58 − 57.05)/(60.69 −
57.05) = **1.52** on IF test means (val seed 0: 1.54). Formally **passes** (≥ 0.5), but
the number is not meaningful as "headroom recovered": the exact arm is **not a
ceiling**. It fits the local head objective better than KP (head train accuracy last
epoch 0.72 vs 0.63) yet gives 1.9 pt *less* through the shared delta-rule readout. So
the gradient of the local head cross-entropy (Adam, 2 epochs) is not the right ceiling
for features judged by the shared readout. KP's update, which drops the
(k+1)-th-unit term, uses the normalised delta head and per-filter RMS steps, works
better here. Exact seeds 1–2 are pending (n=1 for the denominator).

**G2 (depth)**: the reference R1 (backprop through the same cosine top-k
architecture, 4 epochs, seed 0, IF, shared readout; from the reference engineer's
`outputs/cifar_ref/results.jsonl`, read at 19:50) is *below* KP, and its deficit grows
with depth:

| D | R1 IF test (s0) | KP IF test (s0) | gap = R1 − KP | R4 label-free instar IF test (s0) | KP − R4 |
|---|---|---|---|---|---|
| 1 | 60.96 | 62.48 | −1.52 | 57.98 | +4.50 |
| 2 | 61.20 | 65.98 | −4.78 | 57.30 | +8.68 |
| 3 | 58.15 | 69.23 | −11.08 | 56.55 | +12.68 |
| 4 | pending | 70.93 | pending | 56.41 | +14.52 |

G2 as written (gap(4) ≤ 2·gap(1)) is **ill-posed**: gap(1) is negative. It is reported
as *pending / not evaluable*. On the spirit of the gate, the KP ladder does not fall
behind backprop with depth. But the reference R1 is a short-budget (4-epoch) backprop
that gets worse with depth through hard top-k, so it is a weak ceiling. "KP matches
backprop" is **not** established by this. A fair statement is that KP beats the R1 we
have, and that R2 (a standard CNN, val 68.5 at D=2) is a better comparison once its
confirms land.

### Interpretation (provisional; seeds 0–1)

- The **label-derived, aligned, per-layer vector signal is the ingredient that was
  missing**. Label-free arms (sampled, R4 instar, random) get *worse* with depth
  (57 → 55 here, 58 → 56 for R4). KP gets *better* with every layer (62.6 → 66.0 →
  68.9 → 70.8), so depth becomes useful at all. Seed sd ≤ 0.44.
- Caveat: each KP head is trained on the same 4×4-pooled geometry that the shared
  readout uses, so KP features are tuned for this readout.
- IF coding at T=4 costs 0.5–0.7 pt for KP and 0.1–0.3 for sampled (IF-trained weights,
  analog vs IF encoding), more than the "lossless" Fashion result.
- Still missing to claim the **aligned** feedback matters (vs any label signal): DFA and
  shuffled-label KP (confirms b), which have not run.

### How to finish

When the pipeline prints `ALL_DONE` in `runs/cifar.log`, run
`python3 scripts/summarise_local_ladder.py runs/cifar`, update the two tables and the
gates, and copy `runs/cifar/*.json` to `docs/experiments/results/team_cifar_local_ladder_*.json`.

## Controls: DFA and shuffled-label KP (confirms b)

These are the predeclared confirms (b), run to completion with the frozen setting: eta 0.1, IF T=4 training, seeds 0–2, D=1–4. Readout is the shared softmax-delta readout over all layers pooled to 4×4. Every arm starts from the same sampled-patch dictionaries. `kp_shuffled` permutes training labels across samples (`randperm`), so it is a true random-label control.

CIFAR-10 test %, IF encoding (mean ± sd, n=3):

| D | sampled (no learning) | KP (aligned feedback) | DFA (fixed random feedback) | KP, shuffled labels |
|---|---|---|---|---|
| 1 | 56.85 ± 0.38 | 62.67 ± 0.19 | 61.46 ± 0.41 | 38.35 ± 4.16 |
| 2 | 56.15 ± 0.16 | 66.17 ± 0.23 | 63.91 ± 0.15 | 40.10 ± 3.17 |
| 3 | 55.09 ± 0.22 | 69.13 ± 0.48 | 66.23 ± 0.36 | 39.98 ± 2.93 |
| 4 | 54.96 ± 0.06 | 70.98 ± 0.38 | 68.35 ± 0.41 | 39.93 ± 2.86 |

Paired differences (IF test, per seed s0/s1/s2 → mean):

| D | KP − DFA | DFA − sampled | shuffled − sampled |
|---|---|---|---|
| 1 | +1.17/+1.54/+0.93 → **+1.21** | +4.61 | −18.50 |
| 2 | +2.17/+2.27/+2.35 → **+2.26** | +7.76 | −16.05 |
| 3 | +2.98/+2.75/+2.97 → **+2.90** | +11.14 | −15.11 |
| 4 | +2.61/+2.68/+2.61 → **+2.63** | +13.39 | −15.04 |

With analog encoding of the same IF-trained weights, KP − DFA is +1.32 / +2.51 / +2.88 / +2.55 and shuffled stays 9.7–12.4 pt below sampled. The full table, with paired signs for both encodings, comes from `scripts/controls_table_local_ladder.py docs/experiments/results/team_cifar_local_ladder_runs` (per-run JSONs in that folder).

**Reading.**
1. **Labels carry the signal.** With shuffled labels the same rule destroys features: it falls 15–19 pt *below* the untrained sampled-patch floor at every depth and seed. The KP gain is therefore not a side effect of the update dynamics.
2. **Any label-derived per-layer vector error gives most of the benefit.** Fixed random feedback (DFA) already recovers 77–84% of KP's gain over the sampled floor (DFA reuses KP's eta and was not screened separately, which slightly favours KP), and DFA also improves with depth.
3. **Aligned (Kolen–Pollack) feedback adds a consistent extra 1.2–2.9 pt.** All 12 paired seed differences are positive, and the margin grows from D1 to D3 and then plateaus. The sanity check (KP beats DFA and shuffled KP by more than the seed sd) passes.

So, on CIFAR-10 at depth 1–4, the hierarchy is KP > DFA ≫ sampled ≫ shuffled.
