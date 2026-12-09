# Team experiment protocol: moving input and local objective (CIFAR-10, step 2D)

Predeclared before any data run. This file is not edited after its sha256 is logged as the
first line of `outputs/step2d/progress.log`. Results, gates and deviations go in
`docs/experiments/team_cifar_step2d.md`.

## Questions

- **Q1 (moving input).** Does joint local training catch up with greedy training when
  each upper layer's input comes from a slowly updated (EMA, "target") copy of the layers
  below it?
- **Q2 (local objective).** At fixed head capacity (one linear local head per layer), does
  changing *what* the local signal rewards shrink the locality gap and stop it growing
  with depth?

## Starting point (steps 2B and 2C)

CIFAR-10 test, IF T = 4, logistic probe with lambda grid {1e-1, 3e-2, 1e-2, 1e-3, 1e-4},
n = 3: kp_greedy20 D4 75.65 +/- 0.39, D2 71.68; kp_joint (20 epochs) D4 73.82 +/- 0.37,
D2 71.16; dfa_joint (eta 0.03) D4 64.92. R2-long backprop CNN: D4 82.71, D2 77.72 (seed 0).
Seed-0 validation references (D4 logistic probe): kp_greedy20 76.24, kp_joint 74.30.
Step 2C: lower layer-1 eta, staggered start and upper-layer re-initialisation did not
move joint validation by more than 0.5 pt; a 2-layer local head raised local-head fit
but lowered the probe; the joint L4 local head underfits (train acc 0.65 vs 0.80 greedy).

## Unchanged

Everything not listed below is the step-2B setup: shared CIFAR-10 split (45k train /
5k val = last 500 per class / 10k official test, no augmentation), 5x5 LCN ON/OFF input,
standard layer (conv without bias, running-stat normalisation without affine, IF T = 4
theta 2 with the straight-through surrogate, 2x2 max-pool), widths 256, L1 5x5, L2-L4
3x3, readout grid `min(4, side)` per layer, depth D = 4, batch 128, eta 0.03 with cosine
decay, 20 epochs (per layer for greedy, in total for joint), per-filter RMS-normalised
filter step, unit-norm filters, sampled-stack initialisation, exact 10k-image
recalibration of the normalisation statistics after training, the same batch orders and
B draws as step 2B. Local head (when learned): softmax-delta head on the standardised
readout features `fs` (dim F), lr 32, eps 1, wd 2e-3, KP feedback B receiving the head's
transposed delta update with the same decay.

**Locality.** Every local arm runs under `torch.no_grad`, with no autograd and no
cross-layer gradient: a layer's filters receive only an error computed from that layer's
own output and its own local head / local objective. Autograd is used only in unit tests.

**Primary readout.** The logistic probe (`snn.linear_probe`, L-BFGS, standardised, bias,
lambda chosen on val from {1e-1, 3e-2, 1e-2, 1e-3, 1e-4}, fit on 45k train) on the
concatenated readout features of layers 1-2 (D2) and 1-4 (D4) of the D4 stack.
Continuity readout: the shared softmax-delta readout (D4 for screens, D1-D4 for tests).

Code: `src/snn/local_step2d.py` (new; imports the step-2A/2B modules unchanged),
`scripts/run_step2d.py`, `scripts/run_step2d_queue.sh`, `scripts/select_step2d.py`,
`scripts/summarise_step2d.py`, `tests/test_local_step2d.py`. Outputs:
`outputs/step2d/{results,weights}/`, `outputs/step2d/progress.log`.

## Part 2 (Q2): alternative local objectives, greedy-20 screen

Predeclared screen regime: **greedy-20** (step-2B `train_greedy_cosine`: layer l trained
for 20 epochs with eta 0.03 cosine on the frozen, calibrated layers below, then
calibrated and frozen), because it is the best baseline. Head size is fixed: one linear
map F -> 10 per layer, as in the baseline. Only the error delivered to the conv layer
(and, for frozenhead, the head itself) changes; the conv-layer rule downstream of
`d_fs` (the error w.r.t. the standardised readout features) is unchanged:
`d_f = d_fs / sd_f` -> `grid_unpool` -> max-pool switches -> surrogate derivative ->
1/sd -> correlation with the presynaptic input.

- **pred** (baseline, step 2B): `d_fs = e B`, `e = softmax(fs H) - onehot`, H learned,
  B the KP feedback.
- **frozenhead**: H is a fixed random projection, drawn once per layer as
  `N(0, 1) / sqrt(F)` (generator seed `10 * seed + layer + 9000`, layer 0-based) and
  never updated (no learning, no decay). `e = softmax(fs H) - onehot`, and the layer
  receives `d_fs = e H^T`, i.e. B = H^T, fixed. Since H belongs to the layer and never
  changes, this is the exact gradient of the layer's own cross-entropy through its fixed
  head (no weight transport problem, no cross-layer signal).
- **predsim**: the Nokland & Eidnes (2019) predsim combination at fixed head capacity,
  with the similarity term computed on the layer's own standardised readout features
  `fs` (no extra conv in the similarity branch). For a minibatch X = fs (B x F):
  `S(X)` = correlation matrix of the rows (each row centred by its mean over features,
  then L2-normalised, eps 1e-8; `S = N N^T`); `T = S(onehot(y))` (1 for same class,
  -1/9 otherwise); `L_sim = mean_ij (S_ij - T_ij)^2`; total local loss
  `L = (1 - beta) CE_mean + beta L_sim` with **beta = 0.99** (fixed, as in the paper).
  The layer receives `d_fs = (1 - beta) e B + beta * batch * dL_sim/dfs`, where the
  CE part uses the KP feedback B (as the baseline) and `dL_sim/dfs` is computed
  analytically inside the layer. The head H and B are updated exactly as in the
  baseline (driven by e; beta does not scale the head update). Unit test: in float64,
  the analytic `dL_sim/dfs` matches autograd of `L_sim`, and with B = H^T the whole
  single-layer filter update equals autograd of that layer's predsim loss w.r.t. its
  filters (analog mode, normalisation statistics held constant).

Screen: seed 0, validation only, both new objectives under greedy-20, D4.
Candidates: pred (`t_kp_greedy20_s0` from step 2B, D4 val 76.24, same code and seed),
frozenhead, predsim. **Rule (scripted, `scripts/select_step2d.py P2`)**: take the
highest D4 logistic-probe val; if pred is within 0.3 pt of that best value, pred wins
(no change); otherwise the best new objective wins. Written to
`outputs/step2d/frozen_P2.txt` before any Part-2 test run.

Test: the frozen objective (if not pred) under greedy-20 at seeds 0, 1, 2 (D2 and D4,
val and test). Seed 0 reuses the screen run's final layers (training is deterministic;
the screen only lacked the test encoding). If pred is frozen, no Part-2 test runs.

Descriptive (lowest priority, if budget allows): the best-val new objective (the frozen
one if any, else the higher-val of frozenhead / predsim) under plain joint-20, seed 0,
val and test. Not used for any selection or gate.

## Part 1 (Q1): EMA target copy for joint training

**kp_joint_ema(tau)**: the step-2B joint regime with the pred objective, except for the
input of layers l > 1. Besides the online layers 1-4, an EMA copy of layers 1-3 is kept
(filters and normalisation running mean / var). Per minibatch, for l = 1..4 in order:

1. online layer l takes its usual local step (`local_joint.layer_step`, unchanged) on
   input `x_l`, where `x_1` is the coded image and `x_l` (l > 1) is the output of the EMA
   copy of layer l - 1 on `x_{l-1}`;
2. the EMA copy of layer l is updated towards the online layer l after that step:
   `w_ema <- tau w_ema + (1 - tau) w`, `mean_ema <- tau mean_ema + (1 - tau) mean`,
   `var_ema <- tau var_ema + (1 - tau) var` (initialised as an exact copy of the online
   layer after its first step); the EMA forward uses `normalize(w_ema)` (unit-norm
   filters, as the online layers) and the EMA running statistics (no batch statistics);
3. `x_{l+1}` = EMA copy of layer l applied to `x_l` (standard block, IF, max-pool).

Layer l's own learning (head, KP feedback, statistics, filter step, eta schedule) is
unchanged; the EMA copy is a training-time device only: after training, the online
layers are calibrated and probed as in step 2B. The EMA update has no gradient and no
cross-layer signal. Steps per epoch: 352 (7040 in total); tau = 0.99 averages over
about 100 steps (0.3 epoch), tau = 0.999 over about 1000 steps (2.8 epochs).

Screen: seed 0, validation only, tau in {0.99, 0.999}. Candidates: plain joint
(`t_kp_joint_s0` from step 2B, D4 val 74.30), ema0.99, ema0.999. **Rule
(`select_step2d.py P1`)**: highest D4 logistic-probe val; if plain joint is within 0.3 pt
of the best, plain joint wins (no change); otherwise the best tau wins. Written to
`outputs/step2d/frozen_P1.txt` before any Part-1 test run. If an EMA variant wins: test
at seeds 0-2 (seed 0 reuses the screen weights).

## Gates (logistic probe, test, IF, n = 3; R2-long fixed at 82.71 D4 / 77.72 D2)

"Best new arm" = the tested (n = 3) new arm (Part-2 frozen objective or Part-1 frozen
EMA variant) with the highest D4 test mean. If no new arm passes its screen, there is no
tested new arm and G1-G3 are reported as FAIL (not reached), with the screen values.

- **G1 (beats greedy-20)**: best new arm D4 >= 75.65 + 1.0 = 76.65.
- **G2 (locality gap)**: 82.71 - best new arm D4 <= 6.0.
- **G3 (gap does not grow)**: for the best new arm, (82.71 - D4) <= (77.72 - D2).
- **G4 (Q1, joint catches up)**: EMA joint (frozen tau) D4 >= greedy-20 D4 - 0.5 = 75.15.
  If plain joint is frozen, G4 is FAIL (no EMA variant passes its screen).

## Compute and operations

One Apple-silicon Mac (MPS), one resumable queue `scripts/run_step2d_queue.sh` under
nohup + `caffeinate -i -w`, in this order (which is also the priority order for cuts,
first = highest priority): Part-2 screen -> freeze -> Part-2 tests; Part-1 screen ->
freeze -> Part-1 tests; descriptive joint run. Finished runs are skipped (result JSON
has `"done": true`); training state is checkpointed every epoch and resumed. Before each
run the queue checks `pmset -g batt` and, on battery below 30 %, polls until AC power is
back. Budget about 10 h; if it is exceeded, parts are cut from the end of the order and
the cut is disclosed. Results, the progress log and the frozen files are copied to
`docs/experiments/results/team_cifar_step2d/`.
