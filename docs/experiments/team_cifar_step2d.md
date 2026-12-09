# Team experiment: moving input and local objective (CIFAR-10, step 2D) — results

Protocol (predeclared before any data run; its sha256 is the first line of the progress log
and still matches the file): `docs/experiments/team_cifar_step2d_protocol.md`. Raw JSONs,
progress log and frozen selection files: `docs/experiments/results/team_cifar_step2d/`.
Tables below are produced by
`scripts/summarise_step2d.py docs/experiments/results/team_cifar_step2d` (same output as on
the original `outputs/step2d/`).

**Status: complete.** All predeclared parts ran (Part-2 screen and freeze, Part-1 screen,
freeze and n = 3 test, descriptive joint run); nothing was cut. Queue wall time about 5.3 h
on one Apple-silicon Mac (budget 10 h), with no power waits, resumes or failures.

All numbers: CIFAR-10, IF T = 4, standard layer, layer-local rules only (no autograd, no
cross-layer gradient), logistic probe (L-BFGS, standardised, lambda in
{1e-1, 3e-2, 1e-2, 1e-3, 1e-4} chosen on val), test unless marked val. Reference ceiling
R2-long backprop (seed 0): D4 82.71, D2 77.72. Backprop networks are reference ceilings only.

## Questions

- **Q1 (moving input).** Does joint local training catch up with greedy training when each
  upper layer is fed by a slowly updated EMA ("target") copy of the layers below?
- **Q2 (local objective).** At fixed head capacity (one linear local head per layer), does
  changing what the local signal rewards (fixed random head, or prediction + similarity)
  shrink the locality gap and stop it growing with depth?

## Headline

| arm (test, n = 3) | D2 | D4 | R2 gap D2 | R2 gap D4 | gap growth D2 -> D4 |
|---|---|---|---|---|---|
| kp_greedy20 (pred; step 2B + post-hoc seeds 1-2) | 71.68 ± 0.49 | **75.65 ± 0.39** | 6.04 | **7.06** | +1.02 |
| kp_joint 20 ep (pred; step 2B) | 71.16 ± 0.59 | 73.82 ± 0.37 | 6.56 | 8.89 | +2.33 |
| **kp_joint_ema0.99** (pred; this step) | 71.60 ± 0.34 | 74.72 ± 0.28 | 6.12 | 7.99 | +1.87 |

- **Q1:** the EMA input copy (tau = 0.99) helps joint training on every seed: +0.75 / +1.05 /
  +0.91 pt at D4 (s0 / s1 / s2, paired with step-2B kp_joint; mean +0.90). It closes about half
  of the joint-greedy gap but not all of it: it is still 1.02 / 0.95 / 0.80 pt below greedy-20
  (paired by seed), and G4 misses its threshold by 0.43 pt.
- **Q2:** neither new objective survives the screen. On seed-0 validation, D4 drops from 76.24
  (pred) to 70.82 with predsim and to 55.60 with frozenhead, so pred stays frozen and no
  Part-2 test runs were made.
- **Gates:** all four FAIL. The best local arm is still greedy-20, at 7.06 pt below R2-long at
  D4, and its gap still grows from D2 to D4.

## Gates (exactly as predeclared)

"Best new arm" = the tested (n = 3) new arm with the highest D4 test mean. Only one new arm
was tested (kp_joint_ema0.99), so it is the best new arm.

| gate | criterion | value | verdict |
|---|---|---|---|
| G1 beats greedy-20 | best new arm D4 >= 75.65 + 1.0 = 76.65 | 74.72 (kp_joint_ema0.99) | **FAIL** |
| G2 locality gap | 82.71 - best new arm D4 <= 6.0 | 7.99 | **FAIL** |
| G3 gap does not grow | (82.71 - D4) <= (77.72 - D2), best new arm | 7.99 vs 6.12 (growth +1.87) | **FAIL** |
| G4 joint catches up (Q1) | EMA joint (frozen tau) D4 >= 75.65 - 0.5 = 75.15 | 74.72 (0.43 short) | **FAIL** |

## Selection integrity

- Protocol sha256 `90ec82af…6191b` was logged as the first line of the progress log, before
  the smoke timings and the queue start. It still matches the file.
- `frozen_P2.txt` (= `pred`) was written by `scripts/select_step2d.py P2` straight after the
  two Part-2 screens. Because pred was frozen, no Part-2 test runs depend on it.
- `frozen_P1.txt` (= `0.99`) was written by `select_step2d.py P1` after both EMA screens and
  before the first Part-1 test line (the seed-0 test scores the screen's final layers, as
  predeclared; seeds 1-2 were trained afterwards).
- Both rules used only seed-0 D4 logistic-probe validation accuracy.

## Part 2 (Q2): local objectives, greedy-20 screen (seed 0, validation)

| candidate | D2 val | D4 val | lam D4 | D4 shared val | D4 probe train | local-head train acc L1-L4 | filter cosine to init L1-L4 |
|---|---|---|---|---|---|---|---|
| pred (step-2B t_kp_greedy20_s0) | 72.20 | **76.24** | 0.03 | 69.70 | 91.93 | 0.628 / 0.685 / 0.743 / 0.804 | 0.18 / 0.08 / 0.23 / 0.28 |
| frozenhead | 57.32 | 55.60 | 0.03 | 43.56 | 72.52 | 0.156 / 0.162 / 0.358 / 0.463 | 0.02 / 0.06 / 0.02 / 0.02 |
| predsim (beta 0.99) | 68.36 | 70.82 | 0.03 | 64.98 | 90.55 | 0.621 / 0.648 / 0.691 / 0.697 | 0.33 / 0.22 / 0.13 / 0.41 |

Rule: pred is within 0.3 pt of the best (it *is* the best, by 5.4 pt), so **pred is frozen**.

- **frozenhead** collapses. Its local heads stay near chance in layers 1-2 (0.16 train acc)
  and the filters end almost orthogonal to their sampled initialisation (cosine about 0.02).
  The layers moved a lot but fitted the fixed random readout poorly, and D4 is worse than D2.
  Its validation (57.32 / 55.60) is below the untrained no-learning floor (sampled_std, IF,
  test 60.88 / 60.68 in step 2A), so learning with a fixed head was actively destructive.
- **predsim** is 5.4 pt below pred at D4 and 3.8 pt below at D2. Its local heads fit less
  well in the upper layers (L4 0.70 vs 0.80). The probe fits the training set about as well
  as for pred (90.6 vs 91.9) but validates 5.4 pt lower, so the features generalise worse
  rather than being less separable on train.

Descriptive (not used for any selection or gate): predsim under plain joint-20, seed 0,
gives D2 67.45 / D4 69.01 test (val 67.34 / 69.32). That is 5.2 pt below step-2B kp_joint
seed 0 (74.23 test), about the same deficit as in the greedy screen.

## Part 1 (Q1): EMA target copy for joint training

Screen (joint-20, pred, seed 0, validation):

| candidate | D2 val | D4 val | lam D4 | D4 shared val | local-head train acc L1-L4 | filter cosine to init L1-L4 |
|---|---|---|---|---|---|---|
| plain joint (step-2B t_kp_joint_s0) | 71.80 | 74.30 | 0.03 | 65.38 | 0.628 / 0.664 / 0.686 / 0.652 | 0.18 / 0.09 / 0.26 / 0.50 |
| ema tau 0.99 | 72.16 | **75.44** | 0.01 | 67.92 | 0.628 / 0.671 / 0.708 / 0.738 | 0.18 / 0.04 / 0.09 / 0.10 |
| ema tau 0.999 | 71.74 | 73.74 | 0.03 | 64.44 | 0.628 / 0.667 / 0.685 / 0.657 | 0.18 / 0.04 / 0.15 / 0.33 |

Rule: the best (tau 0.99, 75.44) beats plain joint by 1.14 pt, which is more than the 0.3-pt
tie margin, so **tau = 0.99 is frozen**.

Test, n = 3 (logistic probe, IF):

| seed | D2 test | D4 test | D4 val | lam D2/D4 | plain joint D4 test (2B) | greedy-20 D4 test | EMA - joint | EMA - greedy |
|---|---|---|---|---|---|---|---|---|
| 0 | 71.64 | 74.98 | 75.44 | 0.01/0.01 | 74.23 | 76.00 | +0.75 | -1.02 |
| 1 | 71.25 | 74.76 | 75.20 | 0.01/0.03 | 73.71 | 75.71 | +1.05 | -0.95 |
| 2 | 71.92 | 74.43 | 74.98 | 0.01/0.01 | 73.52 | 75.23 | +0.91 | -0.80 |
| mean | 71.60 ± 0.34 | 74.72 ± 0.28 | | | 73.82 ± 0.37 | 75.65 ± 0.39 | +0.90 | -0.92 |

Shared softmax-delta readout, test D1-D4 (continuity readout), EMA 0.99:
s0 58.83 / 62.27 / 65.66 / 67.40, s1 58.71 / 62.47 / 65.80 / 67.31, s2 58.50 / 61.93 / 65.45 / 67.06.

At D2 the EMA effect is smaller and mixed (-0.15 / +0.64 / +0.84). Layer 1 is bit-identical
with and without the EMA copy, as it should be, because its input is the image.

## Interpretation

**Q1 (moving input): partly supported, not sufficient.** A slow target copy of the lower
layers repairs part of what makes joint training worse than greedy:
- the joint L4 local head, which underfitted in step 2C (train acc 0.65), now fits at 0.74,
  close to greedy's 0.80;
- D4 rises by +0.9 pt on every seed.

So input non-stationarity is a real cause of the joint deficit. It is not the whole cause,
because about 0.9 pt remains to greedy-20. Greedy also gets 4x the data passes (80 vs 20
epochs), and that confound is still untested. The effect depends on tau: tau = 0.999 (lag of
about 2.8 epochs in a 20-epoch cosine schedule) is worse than no EMA at all. The surviving
setting is tau = 0.99, a lag of about 0.3 epoch.

**Q2 (local objective): negative at the tested points.** Neither alternative beats the plain
learned-head prediction objective at fixed head capacity. frozenhead ends below the
no-learning floor. The likeliest cause is the RMS-normalised filter step moving filters by
about eta under a weak, unscreened signal, which erases the sampled dictionary (see the
RMS-normalisation remark at the end of the predsim audit). With the head fixed, only the
filters learn, so this is not a clean capacity-matched test, and the frozenhead negative is
uninformative about fixed-head objectives as such. The predsim result is the more
surprising one because it contradicts the literature, so it gets its own audit below.

### Is the predsim result an implementation or tuning artefact?

What was checked, and how:

- **Derivative and sign: correct.**
  - `sim_loss_grad` matches autograd of `L_sim` in float64 (relative tolerance 1e-8) at three
    (batch, dim) sizes.
  - The full single-layer predsim filter update (analog mode, B = H^T, statistics held
    constant) matches autograd of `(1 - beta) CE_mean + beta L_sim` with respect to the
    filters.
  - Filters move by `w - eta * grad`, which is descent.
  - `T = S(onehot)` gives 1 for the same class and -1/9 otherwise, as specified.
  - With beta = 0, predsim is bit-identical to pred, and the head and B updates are the
    pred ones.
  - All 10 unit tests in `tests/test_local_step2d.py` pass.
- **Scaling: as specified.** The code sends `d_fs = (1 - beta) e B + beta * batch * dL_sim/dfs`
  and later divides the filter gradient by the batch size. That is exactly the gradient of
  `(1 - beta) CE_mean + beta L_sim`, the same mean-over-batch / mean-over-matrix convention
  as the authors' loss.
- **"eta not re-screened for the new loss scale" is not the mechanism.**
  - The filter step is per-filter RMS-normalised (a bias-corrected moving average of the
    squared per-filter gradient norm).
  - So a global rescaling of the loss leaves the step size unchanged: the 0.01 weight on CE
    does not shrink the step, and the effective step size is the same as for pred.
  - What was not re-screened is eta for the new gradient *direction*, and beta itself.
- **What beta = 0.99 means here (short CPU check on layer 1, real CIFAR batches, no training
  results involved).**
  - In this feature space (F = 4096 standardised pooled features, row norm about 64), the
    raw similarity gradient is about 100x smaller than the raw CE gradient.
  - So beta = 0.99 yields roughly *equal* contributions: the norm ratio of the sim part to
    the CE part of the filter gradient is 1.66 / 0.69 / 1.14 / 1.26 at steps 1 / 20 / 100 / 300.
  - The two parts are nearly orthogonal (mean per-filter cosine 0.02-0.29).
  - Because each step is RMS-normalised, predsim therefore takes roughly half of each step in
    the pred direction and the other half in a largely unrelated direction.
  - The paper's beta = 0.99 was tuned for a different similarity space, so its numerical
    value does not transfer. It is an untuned point here, not "the paper's setting".
- **Deliberate departures from Nokland & Eidnes (2019), fixed by the protocol.**
  - Here the similarity is taken on the layer's own standardised grid-pooled readout
    features, with no extra conv in the similarity branch. In the authors' reference
    implementation, as recalled and not re-checked here, it is taken on a learned 3x3 conv
    of the feature map, reduced by per-channel spatial standard deviation, and trained by
    backprop inside the block.
  - Here the layer is spiking (IF) with a straight-through surrogate, the head is a
    normalised-LMS softmax head with KP feedback, training is greedy for 20 epochs per layer
    with an RMS-normalised filter step, and there is no dropout. The paper's VGG-scale
    results were obtained with Adam and much longer training.
  - So a similarity term computed on fixed raw pooled features is a different (and weaker)
    signal than the paper's learned similarity projection.

**Verdict.** An implementation bug is very unlikely: the derivative, sign and scaling are
verified against autograd, and beta = 0 reproduces pred bit for bit. A tuning artefact
*cannot* be excluded:
- beta, eta and the head learning rate were not screened for predsim;
- there is one seed;
- beta = 0.99 amounts to a roughly 50/50 mix in this space, not the strongly sim-dominated
  mix the number suggests.

Even so, the 5.4-pt validation deficit is about 14x the seed-to-seed standard deviation
(about 0.4). Because beta = 0 is exactly pred, the natural next question is whether *any*
beta in (0, 0.99) beats pred, not whether a better eta rescues beta = 0.99. The result
should be read as "predsim with the similarity on fixed pooled features, at beta = 0.99,
loses to pred here", not as a refutation of Nokland & Eidnes.

The same RMS-normalisation remark applies to frozenhead. The step size does not shrink when
the local signal is weak or noisy, which is consistent with its filters ending almost
orthogonal to their initialisation. That arm was also not eta-screened.

## Caveats

- Screens are seed 0, validation only, n = 1 per candidate (as predeclared). The objective
  screen margins (5.4 and 20.6 pt) are far beyond seed noise. The EMA tau screen margin
  (1.14 pt) is confirmed by the n = 3 paired test.
- Only two tau values and one point per new objective were tried. No new hyper-parameter
  (eta, beta, head learning rate) was screened for the new objectives.
- The R2-long ceiling is seed 0 only (82.71 / 77.72), as fixed in the protocol.
- The greedy-20 and kp_joint references come from step 2B (and post-hoc greedy seeds 1-2).
  Their JSONs are in `ref/` of the results folder. The comparisons use the same code
  (the new code paths reduce bit-identically to the step-2B functions, per the unit tests), the same seeds, batch orders and probe.
- Joint-vs-greedy is matched in per-layer updates (7040) but not in data passes (20 vs 80
  epochs). The EMA result does not resolve that confound.
- The seed-0 EMA test reuses the screen-selected weights (predeclared). Seed 0 shows the
  smallest paired gain (+0.75); the unselected seeds give +1.05 and +0.91.
- The descriptive joint-predsim D4 probe chose lambda 0.1, the edge of the grid.
- The descriptive joint-predsim run is n = 1 and was not used for any decision.

## Deviations from the protocol

- None in the selection or test procedure. Both frozen files were written by the scripted
  rules before any run that depends on them. Part 2 froze `pred`, so no Part-2 tests ran.
- **Write-up by a separate agent.** The experimenter agent wrote the protocol and code and
  ran the queue to `ALL_DONE`. It was then cut off by a usage limit before writing this
  results document. A separate agent wrote this document. It did not run any training; it
  only ran the unit tests, the summary script and a short CPU diagnostic of the predsim
  gradient magnitudes (layer 1, 300 steps, not a result of this step).
- `scripts/summarise_step2d.py` requires the results root as its argument; it was run on
  both `outputs/step2d` and the copied results folder with identical output.
- **Copied progress log.** In `progress.log` of the results folder, the wall-clock
  timestamps were rewritten as elapsed time since the protocol line, so the log keeps its
  order and durations without dates or clock times. A header line in the file says so.
  Lines are otherwise verbatim. The JSONs and frozen files are copied unchanged; they
  contain no absolute paths.

## Files

- Protocol: `docs/experiments/team_cifar_step2d_protocol.md`
- Code: `src/snn/local_step2d.py` (objectives, greedy and joint regimes with optional EMA
  copy), `scripts/run_step2d.py`, `scripts/run_step2d_queue.sh`, `scripts/select_step2d.py`,
  `scripts/summarise_step2d.py`, `tests/test_local_step2d.py` (10 tests, all pass;
  including bit-identity of pred greedy and plain joint with step 2B, and autograd
  equivalence of the predsim update).
- Results: `docs/experiments/results/team_cifar_step2d/` (`results/`, `ref/`,
  `frozen_P1.txt`, `frozen_P2.txt`, `progress.log`).

## Next steps (suggested)

1. **Combine the two things that work:** greedy-20 is the best recipe and the EMA copy
   helps joint training. Next, test a joint control matched in data passes (80 epochs,
   with and without EMA tau 0.99). This separates "jointness" from "data seen" and says
   whether EMA-joint can reach greedy at equal passes.
2. **A fair predsim test before dropping it:**
   - a small beta screen (for example 0.1 / 0.3 / 0.5 / 0.9), noting that beta = 0 is exactly pred;
   - a similarity term on a per-channel spatial-statistic representation (the paper's
     reduction), still with no learned extra layer;
   - optionally a learned linear similarity projection, which would change head capacity
     and must be declared as such.
3. Drop frozenhead in this form. If a fixed-head variant is revisited, use a lower eta or a
   head on a lower-dimensional pooled representation.
4. Try tau values between 0.99 and 0.999 only if (1) shows that EMA-joint is worth carrying
   forward. tau = 0.999 already hurts.
5. VGG-scale work and augmentation stay NO-GO until a local arm reaches a D4 gap of at most
   6 pt with no growth from D2 to D4 at n = 3. The best arm is still at 7.06 pt with
   +1.02 growth.

## Review

Adversarial reviewer verdict: **ACCEPT with corrections** (applied above). Numbers, gates,
selection integrity, locality, probe recipe and config identity were verified. G1-G4 FAIL.
The EMA input copy gives a real, consistent +0.9 pt for joint training, but greedy-20 remains
the best local recipe. predsim shows no implementation error, but it is untuned at this
point and a genuine but weak negative. frozenhead falls below the no-learning floor and is
uninformative. Recommendation: close out the supervised-local track with one bounded check
(data-pass-matched joint, optionally a predsim beta check), then move the main effort to the
self-supervised local track, with greedy-20 KP (75.65) and EMA joint (74.72) as references.
VGG-scale work and augmentation remain NO-GO.

