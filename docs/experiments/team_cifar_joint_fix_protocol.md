# Team experiment protocol: fixing joint local KP underfitting (CIFAR-10, step 2C)

Predeclared before any data run. This file is not edited after its sha256 is logged to
`outputs/joint_fix/progress.log`. Results, gates and deviations go in
`docs/experiments/team_cifar_joint_fix.md`.

## Goal

Close the CIFAR-10 D4 locality gap on the standard layer to <= 6 pt against R2-long
(82.71 D4 / 77.72 D2, seed 0, logistic probe), with a gap that does not grow from D2 to
D4, preferring the online-compatible joint regime.

## Starting point (step 2B, `docs/experiments/team_cifar_joint_local.md`)

CIFAR-10 test, IF T = 4, logistic probe with lambda grid {1e-1, 3e-2, 1e-2, 1e-3, 1e-4},
eta 0.03 cosine, 20 epochs: kp_joint D4 73.82 +/- 0.37, D2 71.16 (n = 3); kp_greedy20 seed 0
D4 76.00, D2 72.13; dfa_joint seed 0 64.35. Joint upper-layer local heads underfit (L4 head
train accuracy 0.65 joint vs 0.80 greedy). The step-2B reviewer asked to report H1 as
inconclusive: joint-20 vs greedy-5 was not budget-matched and greedy-20 > joint rests on
seed 0 only.

## Unchanged

Everything not listed below is the step-2B setup: shared CIFAR-10 split (45k / 5k val /
10k test, no augmentation), 5x5 LCN ON/OFF input, standard layer (conv, running-stat norm
without affine, IF T = 4 theta 2, 2x2 max-pool), widths 256, L1 5x5 / L2-L4 3x3, readout
grid `min(4, side)` per layer, layer-local KP three-factor rule (local head, error one
step back through the layer's own B, max-pool switches, surrogate derivative, 1/sd,
per-filter RMS-normalised step, unit-norm filters), head lr 32 / eps 1 / wd 2e-3,
batch 128, sampled-stack initialisation, exact 10k-image recalibration after training.
Code: `src/snn/local_std.py`, `src/snn/local_joint.py` (step-2B files copied unchanged).
No autograd and no cross-layer gradient in any local arm: everything runs under
`torch.no_grad`; a conv layer's filters only receive the error of their own local head.

Primary readout: the logistic probe (`snn.linear_probe`, L-BFGS, standardised, bias)
with lambda in {1e-1, 3e-2, 1e-2, 1e-3, 1e-4}, chosen on val, fit on 45k train, at D2
(layers 1-2 of the D4 stack) and D4. Continuity readout: the shared softmax-delta readout
(D4 for screens, D1-D4 for test runs). Mode IF throughout.

## Part A: same-probe baselines (no training)

Re-probe the saved step-2A layer weights (step-2A worktree, `outputs/std_ladder/weights/
c_{kp_std,dfa_std,sampled_std}_if_s{0,1,2}.pt`) with the wide lambda grid, D2 and D4,
val and test. Report the corrected step-2A table (old 3-lambda numbers next to the new
ones). These runs may start before the step-2B extra queue ends because they do not train.

## Greedy-20 baseline (n = 3)

kp_greedy20 seed 0 (step 2B) plus seeds 1-2 from the step-2B post-hoc queue
(`x_kp_greedy20_s{1,2}`, same code, same frozen eta 0.03; not predeclared in step 2B).
No GPU training of this step starts before that queue writes `EXTRA_DONE`.

## Part B: joint underfitting fix (`src/snn/local_joint_fix.py`)

All variants: kp_joint, D4, IF, 20 epochs, eta 0.03 with the step-2B global cosine schedule
(eta_t depends on the global minibatch counter over all 20 epochs), the same batch order,
B draws and initialisation as step 2B. With `variant = none` the trainer is bit-identical
to `local_joint.train_joint` (unit test).

- **lowlr**: per-layer eta multiplier (0.5, 1, 1, 1): layer 1 learns at half the step,
  layers 2-4 unchanged.
- **stagger**: layer l (1-based) takes non-zero filter steps only from epoch 2 (l - 1)
  on (L1 from 0, L2 from 2, L3 from 4, L4 from 6), and keeps training until the end.
  Before its start a layer still runs its forward pass and updates its local head, its
  KP feedback matrix and its normalisation / feature statistics (filter step = 0). Its
  eta is the global cosine value at that step (no per-layer restart).
- **reinit**: epochs 0-1 train layer 1 alone (layers 2-4 do not run). At the start of
  epoch 2, layers 2-4 are re-initialised by the step-2A sampler from the current layer 1
  (layer 1 exactly calibrated on 10k images, then L2 sampled and calibrated, then L3, L4),
  with fresh zero heads and freshly drawn B (same seeds as step 2B); then all four layers
  train jointly for epochs 2-19. Layer 1's trajectory is identical to `none`.

Screen: seed 0, validation only, 20 epochs, all three variants. Candidates are the three
variants plus `none` (the step-2B `t_kp_joint_s0` run, same code and seed; its val D4 is
74.30). **Rule (scripted, `scripts/select_joint_fix.py B`)**: highest D4 logistic-probe
val; every candidate within 0.3 pt of the best is a tie, and the simplest tied candidate
wins in the order none < lowlr < stagger < reinit. Written to
`outputs/joint_fix/frozen_B.txt` before any test run of this step.

Test: the frozen variant at seeds 0, 1, 2 (D2 and D4, val and test). Seed 0 reuses the
screen run's final layers (training is deterministic; the screen only lacked the test
encoding). If `none` is frozen, the step-2B kp_joint n = 3 numbers are the B result and no
new B test runs are made.

## Part C: richer local head (two-layer local head)

Predeclared choice: the **two-layer local head**, not the 4x4 readout grid. Reason: at
D4 the last layer's pooled map is 2x2, so a 4x4 grid does not exist for L4 (and L1-L3
already use 4x4).

Two-layer head on every layer: standardised readout features `fs` (dim F) ->
`h = relu(fs W1)` (hidden 512, no bias) -> logits `h W2`. W1 init N(0, 1/F), W2 init 0.
Both head layers use the step-2B normalised delta update (lr 32, eps 1, wd 2e-3; W2 on
`h`, W1 on `fs`). Error signals: `e = softmax - onehot`; `d_h = (e B2) * [fs W1 > 0]`;
the conv layer receives `d_f = (d_h B1) / sd_f`, then the unchanged conv-layer rule. KP:
B2 and B1 (init 0.01 N(0,1)) receive the transposed updates of W2 and W1 with the same
decay. No gradient reaches the conv layer except through this KP feedback. Unit test:
with B2 = W2^T and B1 = W1^T, `d_f` equals the autograd gradient of the head's summed
cross-entropy w.r.t. `fs`.

Screen: the B-frozen variant with the two-layer head, seed 0, val, 20 epochs.
**Rule (`select_joint_fix.py C`)**: head2 wins only if its D4 val exceeds the same
variant's single-head D4 val by more than 0.3 pt; otherwise head1 (the simpler) is kept.
Written to `outputs/joint_fix/frozen_C.txt` before any C test run. If head2 wins: test at
seeds 0-2 (seed 0 reuses the screen weights). The final **frozen joint configuration** is
the B variant with the C head.

Descriptive (lowest priority, budget permitting): the two-layer head on kp_greedy20,
seed 0, val and test (`train_greedy_head2`, the step-2B greedy recipe with the two-layer
head). Not used for any selection.

## Part D: fair DFA control

dfa_joint (B fixed at the initial random draws, no other change), 20 epochs, eta in
{0.003, 0.01, 0.03}; 0.03 is the step-2B `t_dfa_joint_s0` run (val D4 65.52). Seed 0, val.
**Rule (`select_joint_fix.py D`)**: best D4 val; within 0.3 pt -> the smallest eta.
Written to `outputs/joint_fix/frozen_D.txt`. Test seed 0 (screen weights reused; if 0.03
is frozen, the step-2B test number), then seeds 1-2 at the frozen eta if budget allows.
DFA uses the single-layer head and the plain joint regime (`none`).

## Gates (logistic probe, test, IF; R2-long fixed at 82.71 D4 / 77.72 D2)

- **G1 (joint catches up)**: frozen joint configuration D4 mean (n = 3) >=
  greedy-20 D4 mean (n = 3) - 0.5.
- **G2 (locality gap)**: 82.71 - best local D4 <= 6.0, where "best local" is the higher
  n = 3 test mean of {frozen joint configuration, kp_greedy20}. (The maximum over two
  arms on test is disclosed; both arms are also reported separately.)
- **G3 (gap does not grow with depth)**: for the same arm as G2,
  (82.71 - D4) <= (77.72 - D2). Reported for every n = 3 arm.
- **G4 (aligned feedback)**: frozen joint configuration D4 > tuned dfa_joint D4, paired
  per seed over the seeds where both exist (seed 0 at least), and on the means.

## Compute and operations

One Apple-silicon Mac, MPS. One queue, `scripts/run_joint_fix_queue.sh`, under nohup +
`caffeinate -i -w`, in this order: A; wait for `EXTRA_DONE`; B screen -> freeze -> B
tests; C screen -> freeze -> C tests; D screen -> freeze -> D seed 0 -> D seeds 1-2;
greedy-20 + head2. Every run is skipped when done; training is checkpointed every epoch
and resumed. Before each run the queue checks `pmset -g batt` and, on battery below 30 %,
waits for AC power. Budget about 10 h; parts are cut from the end of the order if over
budget and disclosed. Results: `outputs/joint_fix/results/<tag>.json`, copied with the
progress log and the frozen files to `docs/experiments/results/team_cifar_joint_fix/`.
