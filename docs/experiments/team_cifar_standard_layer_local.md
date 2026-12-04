# Team experiment: layer-local KP / DFA on a standard conv layer (CIFAR-10, step 2A)

Status: protocol predeclared, before any data run. Results complete for the
screen, seeds 0-2 IF and seed 0 analog (analog seeds 1-2 not run, budget). Results are appended below
the protocol; the protocol section is not edited after the first data run (deviations
are listed in their own section).

## Question

Step 1 found that the cosine-top-k / average-pool layer is the dominant gap to backprop:
R2-long (conv + BN + ReLU + max-pool, 20 epochs AdamW) gains +9.4 pt from D2 to D4 on
the shared readout, while backprop through the cosine layer cannot use depth. The shared
softmax-delta readout also underfits by 8-13 pt against a logistic probe.

Does the same layer-local three-factor rule (local head, error one step back through B,
Kolen-Pollack or fixed random B, no autograd across layers) learn better on the
**standard** layer that backprop can train? And what is the cost of locality on that
trainable design, measured against R2-long under an **identical convergent probe**?

## Predeclared protocol

### Shared CIFAR-10 spec (unchanged, shared code)
- Split: 45k train / 5k val (last 500 of each class) / 10k official test; no augmentation.
- Input: per-image, per-colour 5x5 LCN, ON/OFF split, 6 channels (`snn.cifar.onoff`).
- Architecture: L1 5x5 conv, L2-L4 3x3 conv, width 256, 2x2 pooling after every layer.
- Readout geometry: every layer's pooled map average-pooled to `min(4, side)`,
  concatenated over layers (`cifar_ladder.readout_pool`).
- Protocol: select on validation, seed 0 only; freeze; then test seeds 0-2.

### Standard layer (new; `src/snn/local_std.py`)
- `c = conv(x, W)`: no bias; filters kept at unit norm (the scale is irrelevant after the
  normalisation).
- `z = (c - mu) / sqrt(var + 1e-5)`: per-channel normalisation. During training, mu/var
  are an EMA (momentum 0.9) of batch statistics. After a layer is trained they are
  recalibrated **exactly** on 10k training images (fixed random subset per seed/layer),
  then frozen. No learnable affine (no gamma/beta); R2's BN has one (disclosed).
- Activation:
  - analog: `relu(z)`;
  - spiking (IF): deterministic IF neuron driven by the constant current `z / theta`,
    `theta = 2.0`, T = 4 steps, v0 = 0.5 (`if_rate(clamp(z/theta, 0, 1))`), output = spike
    rate. The input to L1 is IF-coded (T = 4) as in the old ladder.
- 2x2 max pooling.

### Local rule (arms `kp_std`, `dfa_std`)
Identical to `snn.local_ladder` except for the layer:
- greedy, bottom-up, lower layers frozen, everything under `torch.no_grad`;
- local linear head on the layer's own pooled output on the readout grid, features
  standardised by running EMA (0.99), softmax-delta update (head lr 32, eps 1, wd 2e-3),
  batch 128;
- `e = softmax - onehot`; `d_f = e B / sd_f`, spread uniformly over each readout-grid cell
  (`grid_unpool`);
- **local backward through the max-pool switches and the activation derivative only**
  (ReLU: `z > 0`; IF: straight-through surrogate `1/theta` on `0 < z < theta`), times
  `1/sqrt(var)` (statistics treated as constants), correlated with the layer's input:
  `dW = conv2d_weight(x, d_c) / batch`;
- per-filter RMS-normalised step (momentum 0.99), linearly decaying to 0, renormalise;
- KP: B gets the head's delta update, transposed, with the same decay (Kolen-Pollack);
  DFA: B fixed random (init 0.01 * N(0,1), the same draw as KP's init);
- initialisation: L1 = the shared `learn_layer(rule="sampled")` dictionary (identical to
  the old ladder); L2+ = the same sampler (one random patch from each of 4 x 256 random
  training images, first 256 kept) applied to the analog output of the frozen standard
  stack below.
- `sampled_std` (no learning floor): the same sampled dictionaries, recalibrated stats.
- Unit test (`tests/test_local_std.py`): with one layer and B = H^T, the update equals
  the autograd gradient of the local head's cross-entropy w.r.t. W (float64, exact).

### Readouts, reported for every arm and depth
- (a) **shared**: the unchanged shared softmax-delta readout (lr 0.5, eps 1, batch 128,
  20 epochs, train-standardised, no bias), at D = 1-4.
- (b) **logreg**: multinomial logistic regression with bias (`src/snn/linear_probe.py`)
  on train-standardised features of the full 45k train split; full-batch L-BFGS (strong
  Wolfe, history 20), up to 500 iterations per lambda, L2 penalty lambda in
  {1e-2, 1e-3, 1e-4} fitted largest first with warm start, **lambda chosen on val**;
  test reported at that lambda. Computed at D = 2 and D = 4 (cost). Train accuracy,
  final gradient norm and iterations are logged so convergence can be checked.
- Every trained confirm run saves its layer states (W, running mean/var) to
  `outputs/std_ladder/weights/<tag>.pt`.

### Screen (validation only; D = 2, seed 0, analog, `kp_std`)
- Grid: eta in {0.03, 0.1, 0.3} x epochs per layer in {2, 5} (6 runs).
- Selection metric: **logreg val accuracy at D = 2**. Highest wins; if another cell is
  within 0.3 pt of the best, prefer 2 epochs over 5, then the smaller eta.
- If eta = 0.3 wins by more than 0.3 pt over eta = 0.1 at the chosen epochs, run one
  extension at eta = 1.0 (same epochs) and apply the same rule.
- Frozen (eta, epochs) are written to `outputs/std_ladder/frozen.txt` before any test run.
- `dfa_std` and the IF variant reuse the frozen setting (not screened separately; this
  favours `kp_std` over `dfa_std`, disclosed).

### Confirms (test)
- D = 4 builds; D = 2 is the first two layers of the same greedy build (identical to a
  separate D = 2 run by construction).
- Arms: `kp_std`, `dfa_std`, `sampled_std`; variants IF (trained and encoded with the IF
  neuron) and analog (ReLU); seeds 0, 1, 2.
- R2-long seed-0 checkpoints (D2, D4; copied read-only from the step-1 worktree) probed
  with both readouts, analog. The shared readout must reproduce the step-1 numbers
  (70.17 / 79.61 test) within 0.2 pt, else the probe pipeline is flagged.
- Old cosine-top-k KP ladder re-run at its frozen setting (eta 0.1, IF T = 4, 2
  epochs/layer), seed 0, with weights saved, probed with both readouts. Its shared
  readout should reproduce the old seed-0 result (70.93 test at D4) within 0.5 pt.
- Order (priority, one training process at a time): screen -> seed 0 (kp_std IF,
  dfa_std IF, sampled IF, kp_std analog, dfa_std analog, sampled analog) -> R2 probes ->
  old-KP re-run -> seeds 1-2 (IF arms first, then analog). Cells not reached within the
  ~4 h budget are reported as missing, with n per cell.

### Gates (predeclared)
- **G1 (standard layer helps local learning).** `kp_std` IF, D = 4, logreg test (mean
  over available seeds) >= old cosine KP IF D = 4 under the **same logreg probe** + 3 pt.
  The old-KP comparable number is the seed-0 re-run (n = 1). Secondary (reported, not
  gating): shared-readout `kp_std` IF D4 vs 70.98 (old KP, n = 3) + 3 = 73.98.
- **G2 (aligned feedback still matters).** `kp_std` - `dfa_std` > 0 on every available seed
  at D = 4, IF, logreg test. Also reported for analog and the shared readout.
- **G3 (cost of locality on a trainable design).** R2-long (seed 0, analog, logreg test)
  - `kp_std` (analog, logreg test) at D = 2 and D = 4, seed-0 paired and against the
  `kp_std` mean. Success if <= 6 pt at D = 4 (seed-0 paired is primary since R2 is n = 1).
  The IF `kp_std` gap is also reported.
- Sanity: `kp_std` > `sampled_std` at D = 4 (logreg), and the shuffled-label conclusion
  from step 1 is not re-tested here.

### Compute and operations
- Shared Mac, MPS, `torch.set_num_threads(3)`, one training process from this experiment
  at a time (the step-1 ceiling queue runs concurrently). Long jobs under nohup +
  `caffeinate -i -w <pid>`; per-layer checkpoints and per-run result files make every
  run resumable; progress in `outputs/std_ladder/progress.log`.
- Before the screen, a timing smoke (60 training steps of one layer, no evaluation) sets
  the budget plan.

## Files
- Code: `src/snn/local_std.py`, `src/snn/linear_probe.py`, `scripts/run_std_ladder.py`,
  `scripts/run_std_queue.sh`, `tests/test_local_std.py`.
- Results: `outputs/std_ladder/results/*.json` (per run; copied to
  `docs/experiments/results/team_cifar_standard_layer_local/` at the end), weights in
  `outputs/std_ladder/weights/`.

## Results

### Screen (validation, seed 0, analog, `kp_std`, D = 2; n = 1 per cell)

Readout named per column.

| eta | epochs/layer | shared D1 val | shared D2 val | **logreg D2 val** | logreg train | lambda | local-head train acc L1/L2 (last epoch) | B-H cosine L1/L2 | filter cos to init L1/L2 |
|---|---|---|---|---|---|---|---|---|---|
| 0.03 | 2 | 55.08 | 55.00 | 68.06 | 75.82 | 1e-2 | 0.552 / 0.531 | 0.91 / 0.91 | 0.77 / 0.70 |
| 0.1 | 2 | 56.14 | 57.20 | 68.56 | 76.39 | 1e-2 | 0.539 / 0.554 | 0.89 / 0.90 | 0.49 / 0.47 |
| 0.3 | 2 | 54.58 | 55.20 | 67.66 | 83.92 | 1e-3 | 0.419 / 0.480 | 0.87 / 0.89 | 0.24 / 0.37 |
| 0.03 | 5 | 56.12 | 57.88 | **69.38** | 78.56 | 1e-2 | 0.587 / 0.601 | 1.00 / 1.00 | 0.52 / 0.51 |
| 0.1 | 5 | 56.62 | 58.86 | **69.52** | 77.87 | 1e-2 | 0.576 / 0.597 | 1.00 / 1.00 | 0.34 / 0.36 |
| 0.3 | 5 | 55.22 | 56.84 | 67.30 | 73.33 | 1e-2 | 0.522 / 0.543 | 1.00 / 1.00 | 0.19 / 0.32 |

**Frozen (by the predeclared rule): eta = 0.03, 5 epochs/layer** (`outputs/std_ladder/frozen.txt`,
11:19, before any test run). The best cell was eta 0.1 / 5 epochs (69.52); eta 0.03 / 5
epochs is within 0.3 pt (69.38) and no 2-epoch cell is, so the tie rule picked the smaller
eta. No eta = 1.0 extension (eta 0.3 lost). The grid is flat: all six cells are within
2.2 pt, 5 epochs beat 2 epochs at every eta (+0.8 to +1.3 at eta <= 0.1), and eta 0.3 is
worst. The chosen eta sits at the bottom edge of the grid, but its neighbour 0.1 is
within 0.15 pt, so the edge does not look binding.

Notes:
- **The shared softmax-delta readout fails badly on these features**: 55-59 val at D2,
  10-12 pt below the logistic probe on the same features (on the old cosine features the
  gap was 8-13 pt, step-1 review). Standard-layer numbers through the shared readout
  understate the features and must not be compared with the cosine ladder on that readout
  alone.
- The logistic probe picked the largest lambda (1e-2, grid edge) in 5/6 cells; at 1e-2
  L-BFGS converged (307-345 iterations, < 500); at 1e-3 / 1e-4 it stopped at the
  500-iteration cap. A stronger penalty might add a little for every arm; the recipe is
  frozen and identical across arms, so comparisons are unaffected.
- Kolen-Pollack alignment B-H reaches 0.998 at 5 epochs.

### Confirms (test; frozen eta 0.03, 5 epochs/layer)

The step-1 ceiling queue was running at the same time.
**n per cell is stated in every cell.** R2-long and the old-KP re-run are seed 0 only
(n = 1) by design. "logreg" = the predeclared logistic probe (lambda chosen on val);
"shared" = the unchanged shared softmax-delta readout. IF = trained and encoded with the
IF neuron (T = 4); analog = ReLU.

#### Test %, readout = logreg

| arm | mode | D2 | D4 |
|---|---|---|---|
| kp_std | if | 69.14 ± 0.13 (n=3) | 71.74 ± 0.18 (n=3) |
| dfa_std | if | 65.81 ± 0.12 (n=3) | 66.67 ± 0.38 (n=3) |
| sampled_std | if | 60.88 ± 0.08 (n=3) | 60.68 ± 0.26 (n=3) |
| kp_std | analog | 68.84 (n=1) | 71.98 (n=1) |
| dfa_std | analog | 66.73 (n=1) | 67.86 (n=1) |
| sampled_std | analog | 63.89 (n=1) | 63.59 (n=1) |
| kp_cosine_old | if | 69.83 (n=1) | 72.58 (n=1) |
| R2long_cnn | analog | 77.72 (n=1) | 82.71 (n=1) |

#### Test %, readout = shared

| arm | mode | D1 | D2 | D3 | D4 |
|---|---|---|---|---|---|
| kp_std | if | 56.93 ± 0.12 (n=3) | 59.62 ± 0.20 (n=3) | 62.03 ± 0.10 (n=3) | 63.09 ± 0.05 (n=3) |
| dfa_std | if | 52.61 ± 0.20 (n=3) | 54.59 ± 0.36 (n=3) | 56.82 ± 0.38 (n=3) | 57.79 ± 0.44 (n=3) |
| sampled_std | if | 43.35 ± 0.15 (n=3) | 41.89 ± 0.27 (n=3) | 39.63 ± 0.31 (n=3) | 39.17 ± 0.27 (n=3) |
| kp_std | analog | 56.14 (n=1) | 58.22 (n=1) | 60.55 (n=1) | 61.22 (n=1) |
| dfa_std | analog | 52.92 (n=1) | 54.19 (n=1) | 55.28 (n=1) | 55.63 (n=1) |
| sampled_std | analog | 45.98 (n=1) | 44.02 (n=1) | 42.57 (n=1) | 42.59 (n=1) |
| kp_cosine_old | if | 62.48 (n=1) | 65.98 (n=1) | 69.23 (n=1) | 70.93 (n=1) |
| R2long_cnn | analog | - | 70.17 (n=1) | - | 79.61 (n=1) |

#### Paired differences (test, per seed)

- logreg D2 if: kp_std - dfa_std {0: 3.14, 1: 3.56, 2: 3.29}; kp_std - sampled_std {0: 8.02, 1: 8.38, 2: 8.37}
- logreg D2 analog: kp_std - dfa_std {0: 2.11}; kp_std - sampled_std {0: 4.95}
- logreg D4 if: kp_std - dfa_std {0: 4.92, 1: 5.39, 2: 4.88}; kp_std - sampled_std {0: 10.64, 1: 11.26, 2: 11.26}
- logreg D4 analog: kp_std - dfa_std {0: 4.12}; kp_std - sampled_std {0: 8.39}
- shared D2 if: kp_std - dfa_std {0: 5.01, 1: 5.3, 2: 4.78}; kp_std - sampled_std {0: 17.66, 1: 17.46, 2: 18.06}
- shared D2 analog: kp_std - dfa_std {0: 4.03}; kp_std - sampled_std {0: 14.2}
- shared D4 if: kp_std - dfa_std {0: 5.63, 1: 5.44, 2: 4.83}; kp_std - sampled_std {0: 24.02, 1: 23.65, 2: 24.09}
- shared D4 analog: kp_std - dfa_std {0: 5.59}; kp_std - sampled_std {0: 18.63}

**Reproduction checks (passed).**
- R2-long seed-0 checkpoints through the shared readout: 70.17 (D2) / 79.61 (D4), exactly
  the step-1 numbers.
- Old cosine KP re-run (eta 0.1, IF, 2 epochs/layer, seed 0): shared 62.48 / 65.98 /
  69.23 / 70.93 at D1-4, exactly the step-1 seed-0 run.
- `kp_std` analog seed 0, D2 logreg val 69.38 = the screen cell (deterministic).

**Logistic-probe diagnostics** (per-lambda tables in the result JSONs):
- On R2 features the probe matches R2's own head (77.72 vs 77.79 at D2, 82.71 vs 82.75 at
  D4): the probe is a faithful readout for a backprop-trained net.
- lambda = 1e-2 (the largest) was chosen for every trained local arm and the IF
  `sampled_std` cells; `sampled_std` analog and R2 chose 1e-3. On the old cosine features
  the probe overfits (train 99.99 % at D4 even at 1e-2) and gains only +1.65 over the
  shared readout (72.58 vs 70.93) (+3.85 at D2); on the trained standard-layer features
  (`kp_std`, `dfa_std`) it gains +8.6 to +12.2, and on `sampled_std` +19 to +22. The shared readout is far from neutral: it suits the cosine/top-k code
  (sparse, unit-norm) and fails on ReLU/IF max-pool codes.
- At the chosen lambda L-BFGS stopped before the 500-iteration cap in every trained-arm
  cell (D2 304-341 iterations; D4 463-494, close to the cap), but hit the cap in all four
  `sampled_std` D4 cells and the `sampled_std` analog D2 cell; smaller lambdas often hit
  the cap. The floor may therefore be slightly underestimated; this does not affect G1-G3.
- Because lambda sits at the grid edge for every local arm, a stronger penalty might add
  something to all of them (old cosine KP most of all, given its 100 % train fit). This
  would not rescue G1 (see below), since it would most likely widen the old-KP margin.

### Gates

All gate numbers use the **logreg** probe on **test** unless stated.

- **G1 FAIL.** `kp_std` IF D4 logreg test 71.74 +/- 0.18 (n = 3) vs old cosine KP IF D4
  logreg 72.58 (n = 1, seed-0 re-run) + 3 = 75.58. Seed-0 paired: -1.00. Secondary (shared
  readout): `kp_std` IF D4 63.09 (n = 3) vs 70.98 + 3 = 73.98, also fails (by far, but the
  shared readout is unfit for these features, see diagnostics).
- **G2 PASS.** `kp_std - dfa_std`, IF, D4, logreg test: +4.92 / +5.39 / +4.88 (seeds 0/1/2).
  Analog (seed 0 only, n = 1): +4.12. Shared readout IF D4: +5.63 / +5.44 / +4.83.
- **G3 FAIL (> 6 pt at D4).** R2-long (seed 0, analog, logreg test) minus `kp_std`:
  - D2: analog seed 0 +8.88 (kp n = 1); IF seed 0 +8.73, vs IF mean (n = 3) +8.58.
  - D4: analog seed 0 **+10.73** (primary; kp n = 1); IF seed 0 +11.13, vs IF mean (n = 3)
    +10.97.
- **Sanity PASS.** `kp_std - sampled_std` at D4, IF, logreg: +10.64 / +11.26 / +11.26;
  analog seed 0 +8.39.

### What the results say

1. **The standard layer does not help the local rule (G1 fails).** Under the identical
   logistic probe, `kp_std` IF D4 (71.7, n = 3) is about 1 pt *below* the old cosine KP
   ladder re-run (72.58, n = 1), not 3 pt above it. At D2 the two are also about equal
   (69.1 vs 69.83). On the shared readout `kp_std` looks far worse (63.1 vs 70.9), but that
   is mostly the readout: the shared softmax-delta readout suits the sparse unit-norm
   cosine code and loses 8.6-12.2 pt on ReLU/IF max-pool features (1.7-3.9 pt on cosine features). Swapping the layer for the
   one backprop trains well does not move local learning; the bottleneck is the rule, not
   the layer.
2. **Aligned feedback matters more on the standard layer (G2 passes).** `kp_std - dfa_std`
   is +4.9 to +5.4 at D4 IF (logreg) on every seed, and +4.1 analog (seed 0). On the
   cosine layer the KP - DFA gap at D4 was 2.6 pt (shared readout, n = 3, step 1). DFA's
   B-H cosine climbs only to 0.17-0.55; KP's reaches 0.998 within an epoch. DFA gains only
   +0.6 to +1.2 from D2 to D4 (logreg), KP +2.5 to +3.1.
3. **The cost of locality on a trainable design is about 11 pt at D4 (G3 fails).** Under the
   identical probe, R2-long minus `kp_std` (seed 0) is 8.9 (analog) / 8.7 (IF) at D2 and
   10.7 / 11.1 at D4. The gap grows with depth: R2 gains +5.0 from D2 to D4, `kp_std` +3.1
   (analog) / +2.6 (IF). The local learner also underfits: its local heads reach only
   0.59-0.67 train accuracy in the last epoch, and the probe fits 85-93 % of train, against
   100 % on R2 features.
4. **Learning is real and depth-dependent.** `kp_std` beats the no-learning floor
   (`sampled_std`) by 8.0-8.4 at D2 and 10.6-11.3 at D4 (IF, logreg). The sampled
   standard stack does not gain from depth at all (60.9 at D2 and D4, IF), and on the
   shared readout it *falls* with depth (43 -> 39), so the depth gain of `kp_std` is
   produced by the local rule.
5. **IF vs analog.** IF is at least as good as analog for `kp_std` (D4 71.7 vs 72.0 seed 0;
   D2 69.1 vs 68.8). The IF neuron costs nothing measurable on this layer. Analog seeds 1-2
   were not run (see deviations), so analog cells are n = 1.

Bottom line for step 2: replacing the cosine top-k layer by conv-norm-ReLU/IF-maxpool
does not improve local learning; it only removes the shared readout's advantage. The
~11 pt gap to R2-long at D4 is the cost of the *rule* (greedy layer-local heads, one
step of feedback, 5 epochs/layer at a small eta), not of the layer. A next step should
target the rule (longer training: 5 epochs beat 2 at every screened eta, and the local
heads are still underfitting; non-greedy or joint layer training; deeper feedback than
one step) rather than the layer.

### Caveats
- The screen is flat (6 cells within 2.2 pt) and the frozen eta (0.03) is at the grid's
  lower edge, with 5 epochs (the grid's upper edge) best at every eta. More epochs per
  layer were not screened; that is the most likely untested lever.
- The logistic probe's lambda was at the grid edge (1e-2, the strongest) for every trained local
  arm, while R2 chose 1e-3. A stronger penalty might add to all local arms, the
  overfitting old cosine KP (train 99.99 %) most; this would widen, not close, the G1
  shortfall.
- The normalisation has no learnable affine (R2's BN has one); it uses EMA statistics
  during training and an exact 10k-image recalibration afterwards.
- R2-long and the old-KP re-run are n = 1 (seed 0). G1 compares an n = 3 mean with an
  n = 1 value; the seed-to-seed sd of `kp_std` IF is 0.1-0.2 pt, much smaller than the
  3.8 pt shortfall.
- `dfa_std` and the IF variant reuse the setting screened on `kp_std` analog (favours
  `kp_std`, disclosed in the protocol).

### Deviations from the protocol
- **Budget cut:** the queue ran 6.4 h (10:29-16:52) against the ~4 h budget (each trained D4 run takes
  ~40 min next to the ceiling queue). It was stopped after the IF seeds 0-2 finished;
  **analog seeds 1-2 (`kp_std`, `dfa_std`, `sampled_std`) were not run**, as the
  predeclared priority (IF arms first) allowed. Analog cells are n = 1. Re-running
  `scripts/run_std_queue.sh` resumes exactly there (finished runs are skipped).
- **Timing smoke not logged:** the predeclared 60-step timing smoke does not appear in `progress.log`; per-layer timings of the screen runs served the same purpose.
- **Doc timestamp:** this file was rewritten during the write-up, so its mtime (16:52) postdates the runs. Predeclaration is evidenced by `scripts/run_std_queue.sh` and `scripts/select_std_screen.py` (last modified 10:29:31, before the queue started at 10:29:57) and by `frozen.txt` (11:19:03), which predates every test run.
- **Lambda grid edge (reviewer check):** extending the probe grid on `kp_std` IF seed 0 D4 gives lambda 3e-2 -> test 71.87 (+0.29) and 1e-1 -> 70.72; no gate changes.
- Otherwise the screen, freeze, probes and confirms ran as predeclared.

### Files (results)
- Per-run results: `docs/experiments/results/team_cifar_standard_layer_local/*.json`
  (copied from `outputs/std_ladder/results/`), progress log alongside.
- Layer weights (W, running mean/var) of every screen and confirm run:
  `outputs/std_ladder/weights/<tag>.pt` (not in git; large).
- Tables and gates: `python scripts/summarise_std_ladder.py`.

## Review

Adversarial reviewer verdict: **ACCEPT with minor corrections** (applied above). Numbers, gates,
locality (no autograd, no cross-layer signal), frozen-eval normalisation, identical probe for R2
and the local arms, and freeze-before-test provenance were all checked; R2 checkpoint MD5s match
step 1 and the shared readout reproduces 70.17 / 79.61 exactly. G1 FAIL, G2 PASS, G3 FAIL. The
~9 pt (D2) / ~11 pt (D4) gap is the cost of *this* greedy 5-epoch local recipe against joint
20-epoch AdamW with BN affine, not a lower bound for local rules.

Step-2b recommendation: change the training regime, not the layer, and do not scale yet:
joint epoch-matched local training (kp_std_joint 20 ep, kp_std_greedy 20 ep/layer, dfa_std_joint),
a local learnable affine, larger local-head capacity, augmentation only afterwards (on both
sides), VGG-8 NO-GO until the D4 gap is <= 6 pt and no longer grows with depth.
