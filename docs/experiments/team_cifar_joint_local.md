# Team experiment: joint, epoch-matched layer-local KP on the standard layer (CIFAR-10, step 2B)

Status: **complete and reviewed** (ACCEPT with corrections, applied below). Screen, all five
predeclared test runs, the supplementary re-probes and a post-hoc greedy-20 extension (seeds 1-2)
ran. Results are appended below the protocol;
the protocol section is not edited after the first data run (deviations are listed in their
own section).

## Question

Step 2A (`docs/experiments/team_cifar_standard_layer_local.md`) trained the standard layer
(conv + running-stat norm + IF/ReLU + max-pool) greedily, bottom-up, 5 epochs per layer,
with a layer-local Kolen-Pollack (KP) three-factor rule. Logistic probe, CIFAR-10 test, IF:

| arm | D2 | D4 |
|---|---|---|
| kp_std greedy, 5 ep/layer (n=3) | ~69 | 71.74 ± 0.18 |
| dfa_std greedy (n=3) | | 66.67 |
| sampled floor (n=3) | | 60.68 |
| R2-long backprop CNN (seed 0, analog, BN, 20 joint epochs AdamW) | 77.72 | 82.71 |

The local heads underfit (own-head train accuracy 0.59-0.67) and 5 epochs was the top of
the screened grid. **Is the ~11 pt locality gap at D4 caused by the greedy, short training
regime?** We test joint, epoch-matched local training (all layers learn at once for the
same 20 epochs that R2-long gets), and a greedy arm with the same per-layer budget to
separate "more epochs" from "jointness".

## Predeclared protocol

### Unchanged from step 2A
- Shared CIFAR-10 spec: 45k train / 5k val / 10k test; no augmentation; 5x5 LCN ON/OFF
  input (6 channels); L1 5x5, L2-L4 3x3, width 256, 2x2 max-pool after each layer;
  readout geometry `min(4, side)` average pool per layer, concatenated.
- Standard layer, local head, local backward (max-pool switches, activation derivative,
  1/sd), per-filter RMS-normalised step, unit-norm filters, head lr 32 / eps 1 / wd 2e-3,
  feature EMA 0.99, norm EMA 0.9, batch 128, B init 0.01 N(0,1). Code reused from
  `src/snn/local_std.py`.
- Primary mode: spiking IF, T = 4, theta = 2. Analog is not run in this step.
- No autograd and no cross-layer gradient in any local arm: every layer learns only from
  its own local head error, sent one step back through its own B.

### Arms (D = 4, seed s)
- **kp_joint**: all 4 layers train simultaneously. Initialisation = the step-2A
  `sampled_std` stack (L1 shared sampled dictionary; L2+ sampled from the analog output of
  the sampled stack below, each layer exactly calibrated), so it starts from the same
  point as the sampled floor. Every minibatch: the IF-coded input goes through layer 1;
  each layer l computes its forward with the *current* (pre-update) weights and EMA
  normalisation, applies its own local KP update, and passes its (pre-update, detached)
  output to layer l+1. 20 epochs total; eta cosine-decayed from eta to 0 over all steps
  (`eta_t = eta * 0.5 (1 + cos(pi t / T))`), same schedule for every layer. Norm stats are
  an EMA during training (initialised from the first batch, as 2A); at the end every layer
  is recalibrated exactly, bottom-up, on 10k training images, and frozen.
- **kp_greedy20**: the step-2A greedy recipe (sampled init of layer l on the trained,
  calibrated stack below; train l with lower layers frozen; calibrate; next) but 20 epochs
  per layer and a cosine-decayed eta per layer (instead of 5 epochs linear). 4x the
  per-layer budget of kp_joint; separates training budget from jointness.
- **dfa_joint**: kp_joint with B fixed at its initial random draw (the same draw as KP).

### Unit tests (before any run)
- One joint step equals running the per-layer local update (`layer_step`) on each layer
  with the same inputs (the pre-update output of the layer below).
- `layer_step` with eta_t = eta reproduces one step of step-2A `train_layer_std` exactly
  (same rule).
- No autograd: the joint step runs under `torch.no_grad` and no tensor requires grad.

### Readouts
- Primary: logistic probe (`snn.linear_probe`, L-BFGS, standardised, bias), lambda grid
  **extended** to {1e-1, 3e-2, 1e-2, 1e-3, 1e-4}, lambda chosen on val, fit on 45k train.
- Probe depths D2 (concatenated features of layers 1-2 of the D4 stack) and D4.
- Continuity: the shared softmax-delta readout at D1-D4, and the local-head
  train accuracy (last epoch) of every layer.

### Screen (validation only; seed 0, IF, kp_joint only)
- eta in {0.01, 0.03, 0.1}, **8 epochs** (budget reason; cosine schedule over 8 epochs),
  logistic probe D4 val accuracy.
- Tie rule: best val; if another eta is within 0.3 pt of the best, prefer the smallest such
  eta. The selected eta is written to `frozen.txt` before any test run and used for all
  three arms. dfa_joint and kp_greedy20 are **not** separately screened (disclosed).
- If the best eta is at the grid edge, this is reported, not extended (budget).

### Test runs, in priority order (cut from the end if over budget, disclosed)
1. kp_joint s0, 2. kp_greedy20 s0, 3. dfa_joint s0, 4. kp_joint s1, 5. kp_joint s2.
Every test run is scored on val and test, D2 and D4.

### Gates (logreg probe, test, IF; references are the fixed step-2A numbers)
- **H1** kp_joint D4 >= 71.74 + 2.0 = 73.74 (beats step-2A greedy-5).
- **H2** 82.71 - kp_joint D4 <= 6.0 (i.e. kp_joint D4 >= 76.71).
- **H3** the gap does not grow with depth: (82.71 - kp_joint D4) <= (77.72 - kp_joint D2).
- **H4** kp_joint D4 > dfa_joint D4 (seed 0).
- Gates use the kp_joint mean over the seeds that ran (n reported); H4 is a paired seed-0
  comparison.
- Attribution (descriptive, no gate): kp_greedy20 vs kp_joint vs step-2A greedy-5 at D2/D4.
  If kp_greedy20 ~ kp_joint > greedy-5, the gap was the budget; if kp_joint > kp_greedy20,
  jointness itself helps; if neither beats greedy-5 by > 1 pt, the regime is not the cause.

### Supplementary (lowest priority, after the test runs)
Re-probe, with the extended lambda grid, the step-2A `c_kp_std_if_s0` weights and the
R2-long D2/D4 seed-0 checkpoints, to check that the grid extension does not move the
reference numbers. The gates stay on the fixed step-2A numbers either way.

### Compute and operations
- One Apple-silicon Mac, MPS, `torch.set_num_threads(3)`. A separate backprop-ceiling
  queue may be running concurrently (not touched); timings are therefore approximate.
- One resumable queue (`scripts/run_joint_queue.sh`) under `nohup` + `caffeinate -i -w`;
  every run writes `outputs/joint_local/results/<tag>.json` and is skipped when done;
  training state is checkpointed every epoch and resumed; progress in
  `outputs/joint_local/progress.log`.
- Budget ~10 h wall clock in total.

## Files
- `src/snn/local_joint.py`: `layer_step`, joint and greedy-cosine trainers.
- `tests/test_local_joint.py`.
- `scripts/run_joint_local.py` (runner), `scripts/run_joint_queue.sh` (queue),
  `scripts/select_joint_screen.py` (tie rule), `scripts/summarise_joint_local.py`.
- Results: `docs/experiments/results/team_cifar_joint_local/`.

## Results

All numbers: CIFAR-10, IF (T = 4) local arms, logistic probe unless stated. Raw
output of `scripts/summarise_joint_local.py` (n = 1 per row):

### Screen (val, seed 0, kp_joint, 8 epochs)

| eta | D4 logreg val | lam | D4 shared val | head train acc L1-L4 |
|---|---|---|---|---|
| 0.01 | 69.48 | 0.03 | 57.06 | 0.601 / 0.598 / 0.561 / 0.314 |
| 0.03 | 72.06 | 0.01 | 62.04 | 0.618 / 0.631 / 0.633 / 0.537 |
| 0.1 | 71.26 | 0.01 | 61.90 | 0.606 / 0.612 / 0.625 / 0.537 |

### Test runs (IF)

| run | D2 logreg val | D2 logreg test | D4 logreg val | D4 logreg test | lam D2/D4 | D4 logreg train | shared test D1/D2/D3/D4 | head train acc L1-L4 | train min |
|---|---|---|---|---|---|---|---|---|---|
| t_dfa_joint_s0 | 65.14 | 63.97 | 65.52 | 64.35 | 0.01/0.03 | 80.53 | 50.12/51.43/53.30/54.37 | 0.551 / 0.561 / 0.584 / 0.595 | 39 |
| t_kp_greedy20_s0 | 72.20 | 72.13 | 76.24 | 76.00 | 0.03/0.03 | 91.93 | 58.83/63.04/66.97/69.26 | 0.628 / 0.685 / 0.743 / 0.804 | 57 |
| t_kp_joint_s0 | 71.80 | 71.79 | 74.30 | 74.23 | 0.01/0.03 | 87.00 | 58.83/61.82/64.78/65.29 | 0.628 / 0.664 / 0.686 / 0.652 | 23 |
| t_kp_joint_s1 | 71.60 | 70.61 | 74.16 | 73.71 | 0.01/0.03 | 87.02 | 58.71/61.84/64.49/64.75 | 0.628 / 0.663 / 0.685 / 0.652 | 23 |
| t_kp_joint_s2 | 71.62 | 71.08 | 73.80 | 73.52 | 0.03/0.03 | 86.90 | 58.50/61.77/64.44/64.64 | 0.628 / 0.662 / 0.681 / 0.648 | 23 |

### Supplementary re-probes (extended lambda grid)

| run | depth | logreg val | logreg test | lam |
|---|---|---|---|---|
| sup_r2_D2_s0 | 2 | 77.92 | 77.70 | 0.001 |
| sup_r2_D4_s0 | 4 | 83.58 | 82.72 | 0.001 |
| sup_step2a_kp_std_if_s0 | 2 | 68.88 | 68.75 | 0.03 |
| sup_step2a_kp_std_if_s0 | 4 | 72.30 | 71.87 | 0.03 |

### Gates (kp_joint n=3: D2 71.16, D4 73.82 ± 0.37)

- H1 D4 >= 73.74: INCONCLUSIVE (nominal +0.08 over the bar, below seed SD and probe-grid shift)
- H2 R2 D4 gap 8.89 <= 6.0: FAIL
- H3 gap D4 8.89 <= gap D2 6.56: FAIL
- H4 kp_joint s0 D4 74.23 > dfa_joint s0 D4 64.35: PASS (+9.88)
- Attribution s0 D4: greedy-5 71.74 (n=3 mean), greedy-20 76.00, joint-20 74.23; D2: greedy-20 72.13, joint-20 71.79

Timing smoke (logged before the screen): one joint D4 IF minibatch 0.385 s, i.e. ~136 s per
epoch while another job shared the GPU; ~68 s per epoch once it had finished. Train minutes in
the table are wall clock without contention.

### Headline (test, logistic probe, IF)

| arm | n | D2 | D4 | R2 gap D2 (77.72 -) | R2 gap D4 (82.71 -) | train wall |
|---|---|---|---|---|---|---|
| sampled floor (2A) | 3 | | 60.68 | | 22.0 | 0 |
| dfa_std greedy-5 (2A) | 3 | | 66.67 | | 16.0 | |
| kp_std greedy-5 (2A) | 3 | 69.14 | 71.74 ± 0.18 | 8.58 | 10.97 | ~26 min |
| **kp_joint 20 ep** | 3 | **71.16 ± 0.59** | **73.82 ± 0.37** | **6.56** | **8.89** | 23 min |
| kp_greedy20 (post-hoc s1-2) | 3 | 71.68 ± 0.49 | 75.65 ± 0.39 | 6.04 | 7.06 | 57 min |
| dfa_joint 20 ep (seed 0 only) | 1 | 63.97 | 64.35 | 13.75 | 18.36 | 39 min* |

\* dfa_joint's early epochs were slower than kp_joint's (cause not identified: machine load
or power state); same number of steps.

Paired by seed against step-2A greedy-5 (D4 test): s0 +2.65, s1 +2.02, s2 +1.58 (mean
+2.08); D2: +2.80, +1.38, +1.88.

### Gates

| gate | criterion | value | verdict |
|---|---|---|---|
| H1 | kp_joint D4 >= 73.74 | 73.82 ± 0.37 (n=3) | **INCONCLUSIVE** (nominal +0.08; the bar uses step-2A numbers probed at the old grid edge; same-probe seed-0 gain is +2.36) |
| H2 | 82.71 - kp_joint D4 <= 6.0 | 8.89 | **FAIL** |
| H3 | gap D4 <= gap D2 | 8.89 vs 6.56 | **FAIL** (gap still grows with depth, +2.3 pt from D2 to D4) |
| H4 | kp_joint s0 D4 > dfa_joint s0 D4 | 74.23 vs 64.35 | **PASS** (+9.9) |

Attribution (descriptive, seed 0, D4): greedy-5 71.58 (s0; 71.74 n=3 mean) -> joint-20 74.23 ->
greedy-20 76.00. D2: 68.99 -> 71.79 -> 72.13.

### What the results say

1. **The short greedy regime was part of the gap, but not most of it.** Giving every layer
   20 epochs instead of 5 lifts D4 by +2.1 (joint, n=3) to +4.4 (greedy, n=1) and shrinks
   the D4 gap to R2-long from ~11.0 to 8.9 (joint) or 6.7 (greedy-20). No local arm reaches
   the <= 6 pt bar. Even the best arm leaves ~6.7 pt at D4 and ~5.6 pt at D2.
2. **Jointness hurts rather than helps** at matched per-layer updates. Both 20-epoch arms
   give each layer exactly 7040 local updates. Greedy-20 beats joint-20 by +1.8 at D4 and
   +0.3 at D2 (seed 0, n=1). Layer 1 is bit-identical in the two arms (same batch-order and
   B seeds, and layer 1's update never depends on the layers above), so the whole difference
   comes from layers 2-4. There the joint local heads underfit: last-epoch head train
   accuracy is L3 0.69 / L4 0.65 joint vs 0.74 / 0.80 greedy. The likely causes are the
   non-stationary input from still-learning lower layers, and the joint L2+ initialisation
   sampled from *untrained* lower layers. Joint is the cheaper arm (23 vs 57 min) and is
   the only one that could run online. The current cost of that is ~1.8 pt at D4.
3. **The gap still grows with depth** in every arm (joint 6.6 -> 8.9; greedy-20 5.6 -> 6.7;
   greedy-5 8.6 -> 11.0). The growth is smaller with longer training (+1.1 for greedy-20 vs
   +2.4 for greedy-5), so the upper layers gain the most from budget. But the rule/objective
   still does not compose as well as backprop does.
4. **Aligned feedback matters even more under joint training.** DFA with the same eta
   collapses to 64.35. That is below greedy-5 DFA (66.67) and only ~3.7 pt above the sampled
   floor. KP-DFA is +9.9 pt (vs +5 in 2A). DFA was not screened. eta 0.03 for 20 epochs may
   simply be too large for random feedback (its filters move far from init: cosine to init
   0.05-0.25). So this is an upper bound on DFA's handicap, not a tuned comparison.
5. **The shared softmax-delta readout moves with the probe.** Greedy-20 gets D4 69.26
   (2A greedy-5: 63.03) and joint 64.6-65.3. The ranking is the same as under the logistic
   probe.

### Caveats
- **H1 is fragile.** The margin (+0.08) is smaller than the seed sd (0.37). It is also
  smaller than the probe-grid effect: re-probing the step-2A seed-0 weights with the
  extended lambda grid moves greedy-5 D4 from 71.58 to 71.87 (lambda 0.03 was outside the
  old grid). On an identical probe the seed-0 comparison is 74.23 vs 71.87 (+2.36). The
  paired mean on the old 2A probe is +2.08. A same-probe n=3 comparison would probably sit
  around +1.8, just below the bar. The R2 references do not move with the extended grid
  (82.72 / 77.70 vs 82.71 / 77.72).
- kp_greedy20 and dfa_joint are n=1 (seed 0); the greedy-vs-joint attribution rests on one
  seed. Joint seeds vary by sd 0.37 at D4, so a 1.8 pt difference is probably real but
  unreplicated.
- eta was screened on kp_joint at 8 epochs only and reused for 20 epochs and for all arms.
  The 0.03 optimum (0.1 was 0.8 pt worse, 0.01 2.6 pt worse) may not transfer to greedy-20
  or DFA.
- No augmentation and no learnable affine. R2 has both BN affine and AdamW; R2 is n=1
  (seed 0).

### Deviations from the protocol
1. **Wrong statement in the protocol text.** It says kp_greedy20 has "4x the per-layer
   budget of kp_joint". That is wrong. Both arms give each layer 20 epochs = 7040 local
   updates. Greedy-20 costs 4x the data passes (80 vs 20) and ~2.5x the wall clock. The
   comparison is therefore epoch-matched per layer, which is what the task asked for. The
   attribution reading is unaffected.
2. **Post-hoc extension, started and stopped.** After seeing greedy-20 > joint on seed 0,
   `scripts/run_joint_extra.sh` (kp_greedy20 seeds 1-2, marked not predeclared) was queued
   behind the main queue. It was first stopped ~13 s into seed 1 because the laptop was on
   battery, then rerun from scratch on request after the review. Seeds 1-2 completed:
   D4 75.71 / 75.23, D2 71.76 / 71.15 (see "Greedy-20 at n = 3" below).
3. **Operations.** The laptop was on battery for parts of the run, and the backprop-ceiling
   job was still running during the screen (epochs 134 s vs 68 s later). This affects
   timings only; every run has the same number of steps.
4. **Step-2A code and references.** The step-2A code was not in the base commit, so its
   files were copied unchanged from the step-2A worktree. The supplementary re-probes used
   copies of its `c_kp_std_if_s0` weights and the R2-long seed-0 checkpoints (local,
   gitignored `outputs/step2a_ref/`).
5. dfa_joint and kp_greedy20 were not separately screened (predeclared, restated here).
6. After the runs, `src/snn/local_joint.py` and the scripts got lint-only edits (line
   wrapping, `zip(strict=True)`, import order). There is no logic change: the tests re-pass,
   and the summary regenerated from the JSONs is byte-identical.

### Files (results)
`docs/experiments/results/team_cifar_joint_local/`: per-run JSONs (`screen_*`, `t_*`,
`sup_*`), `progress.log` (the queue's full log, including the timing smoke and the FROZEN
line), `frozen.txt` (`0.03`) and `summary.md`. The FROZEN line precedes the first test run.

### Next steps (suggested)
- Replicate kp_greedy20 for seeds 1-2 (`scripts/run_joint_extra.sh`, ~1 h each on mains
  power) before relying on "greedy > joint".
- Fix the joint arm's upper-layer underfitting rather than abandoning it: a per-layer warm-up
  or staggered start (layer l starts learning after epoch k*l), a slower lower-layer eta, or
  re-sampling L2+ init after a short L1 phase. Joint training is the online-compatible
  regime, so closing its 1.8 pt deficit to greedy matters for the project goal.
- Head capacity and the local objective are the remaining suspects for the depth growth.
  Local heads plateau at 0.65-0.80 train accuracy while the probe on the same features
  reaches 87-92 %. Try a richer local head (e.g. a 2-layer local head or a larger readout
  grid), then augmentation. VGG-8 stays NO-GO: the D4 gap is still > 6 pt and still grows
  with depth.

## Greedy-20 at n = 3 (post-hoc, not predeclared)

| arm | n | D2 | D4 | R2 gap D2 | R2 gap D4 |
|---|---|---|---|---|---|
| kp_greedy20 | 3 | 71.68 ± 0.49 (72.13 / 71.76 / 71.15) | 75.65 ± 0.39 (76.00 / 75.71 / 75.23) | 6.04 | 7.06 |
| kp_joint 20 ep | 3 | 71.16 ± 0.59 | 73.82 ± 0.37 | 6.56 | 8.89 |

Greedy-20 beats joint-20 at matched per-layer updates on every seed at D4 (+1.77 / +2.00 /
+1.71). The best local arm still misses the 6 pt bar, and its gap still grows with depth
(6.0 at D2 to 7.1 at D4).

## Review

Adversarial reviewer verdict: **ACCEPT with corrections** (applied above). Locality, the
freeze-before-test order, the probe recipe and every table entry were verified from code,
JSONs and logs. Corrections: H1 is reported as inconclusive; joint-20 vs greedy-5 is not
budget-matched (4x updates, a different eta schedule and probe grid), so only joint-20 vs
greedy-20 isolates jointness; the protocol doc and test file were rewritten after the runs,
so predeclaration is evidenced by the queue and selector scripts and `frozen.txt`, not by
this file. H2, H3 and H4 and the VGG-8 hold are unchanged. Recommended next: re-probe the
step-2A baselines on the wide grid, fix joint-training underfitting in the upper layers, a
richer local head, and an eta-screened DFA control.

