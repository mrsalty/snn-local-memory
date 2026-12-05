# Team experiment: fixing joint local KP underfitting (CIFAR-10, step 2C) — results

Protocol (predeclared before any data run, unchanged since; sha256 logged first in the
progress log): `docs/experiments/team_cifar_joint_fix_protocol.md`. Raw JSONs, progress log
and frozen selection files: `docs/experiments/results/team_cifar_joint_fix/`. Tables below
are produced by `scripts/summarise_joint_fix.py docs/experiments/results/team_cifar_joint_fix`.

**Status: complete.** All predeclared parts (A, B, C, D and the descriptive greedy-20
two-layer head) ran; nothing was cut. Queue wall time about 7.4 h (including about 1 h waiting for the step-2B extra queue) on one Apple-silicon Mac.

All numbers: CIFAR-10, IF T = 4, standard layer, layer-local rules only (no autograd, no
cross-layer gradient), logistic probe (L-BFGS, standardised, lambda in
{1e-1, 3e-2, 1e-2, 1e-3, 1e-4} chosen on val), test unless marked val. Reference ceiling
R2-long backprop (seed 0): D4 82.71, D2 77.72.

## Headline

| arm (test, n = 3) | D2 | D4 | R2 gap D2 | R2 gap D4 | gap growth D2 -> D4 |
|---|---|---|---|---|---|
| kp_greedy20 (20 ep/layer; step-2B seed 0 + post-hoc seeds 1-2) | 71.68 ± 0.49 | **75.65 ± 0.39** | 6.04 | **7.06** | +1.02 |
| kp_joint, 20 ep (step 2B; frozen joint configuration of this step) | 71.16 ± 0.59 | 73.82 ± 0.37 | 6.56 | 8.89 | +2.33 |
| kp_std greedy-5 (step 2A weights, wide-grid re-probe) | 69.08 ± 0.29 | 71.98 ± 0.11 | 8.64 | 10.73 | +2.09 |
| dfa_joint, eta 0.03 (frozen by the D screen) | 64.31 ± 0.34 | 64.92 ± 0.69 | 13.41 | 17.79 | +4.38 |

None of the three predeclared fixes for joint training (B) and not the two-layer local head
(C) beat the plain step-2B joint run on validation, so the frozen joint configuration is
the step-2B `kp_joint` itself. Greedy-20 beats joint on every seed (+1.77, +2.00, +1.71 at
D4). The best local arm is 7.06 pt below R2-long at D4 and its gap grows from D2 to D4.

## Gates

| gate | criterion | value | verdict |
|---|---|---|---|
| G1 joint catches up | joint D4 >= greedy-20 D4 - 0.5 | 73.82 vs 75.15 (1.33 short of the threshold; 1.83 below greedy-20) | **FAIL** |
| G2 locality gap | 82.71 - best local D4 <= 6.0 | 7.06 (kp_greedy20) | **FAIL** |
| G3 gap does not grow | gap D4 <= gap D2 (same arm) | 7.06 vs 6.04 (kp_greedy20) | **FAIL** |
| G4 aligned feedback | joint KP D4 > tuned DFA D4 (paired) | +9.88 / +8.99 / +7.83 (s0/s1/s2) | **PASS** |

G3 fails for every n = 3 arm (growth +1.02 greedy-20, +2.33 joint, +2.09 greedy-5, +4.38
DFA). The goal of this step (D4 gap <= 6 with no growth from D2, preferably joint) is not
reached.

## A. Same-probe baselines (step-2A weights re-probed with the wide lambda grid)

| arm (n = 3) | D2 old grid | D2 wide grid | D4 old grid | D4 wide grid | lambda D2 / D4 (wide, s0-s2) |
|---|---|---|---|---|---|
| kp_std | 69.14 ± 0.13 | 69.08 ± 0.29 | 71.74 ± 0.18 | **71.98 ± 0.11** | 0.03/0.03, 0.01/0.03, 0.01/0.01 |
| dfa_std | 65.81 ± 0.12 | 65.81 ± 0.12 | 66.67 ± 0.38 | **67.25 ± 0.58** | 0.01/0.01, 0.01/0.03, 0.01/0.03 |
| sampled_std | 60.88 ± 0.08 | 60.91 ± 0.06 | 60.68 ± 0.26 | **60.68 ± 0.31** | 0.01 everywhere |

The wide grid moves the step-2A numbers by at most +0.6 pt (DFA D4). Corrected step-2A
table (D4, wide grid): kp_std 71.98, dfa_std 67.25, sampled 60.68. With the corrected
greedy-5 baseline, the step-2B H1 margin (joint-20 minus greedy-5) is 73.82 - 71.98 =
+1.84 rather than +0.08 — but that comparison is not budget-matched (20 vs 5 epochs per
layer). The comparison matched in per-layer updates (7040 per layer) is joint-20 vs greedy-20, and
greedy wins by 1.83 pt (n = 3, all seeds). It is not matched in data passes: greedy makes 4x
the passes (80 vs 20 epochs) and takes ~4x the wall time, and a joint run with matched data
passes was not tested.

## Greedy-20 baseline (n = 3)

| seed | D2 val | D2 test | D4 val | D4 test | local-head train acc L1-L4 |
|---|---|---|---|---|---|
| 0 (step 2B) | 72.20 | 72.13 | 76.24 | 76.00 | 0.628 / 0.685 / 0.743 / 0.804 |
| 1 (post-hoc) | 72.12 | 71.76 | 76.10 | 75.71 | 0.631 / 0.684 / 0.740 / 0.797 |
| 2 (post-hoc) | 72.06 | 71.15 | 76.42 | 75.23 | 0.625 / 0.681 / 0.734 / 0.793 |
| mean | | 71.68 ± 0.49 | | 75.65 ± 0.39 | |

Seeds 1-2 were not predeclared in step 2B (post-hoc, same code and frozen eta). The step-2B
reviewer's concern that greedy-20 > joint rested on seed 0 alone is resolved: the paired
difference is +1.77 / +2.00 / +1.71.

## B. Joint underfitting fix: validation screen (seed 0, 20 epochs, all four variants)

| variant | D2 val | D4 val | lam D4 | D4 shared val | local-head train acc L1-L4 | L1-L4 filter cosine to init |
|---|---|---|---|---|---|---|
| none (step 2B `t_kp_joint_s0`) | 71.80 | 74.30 | 0.03 | 65.38 | 0.628 / 0.664 / 0.686 / 0.652 | 0.18 / 0.09 / 0.26 / 0.50 |
| lowlr (L1 eta x0.5) | 71.20 | **74.40** | 0.01 | 65.32 | 0.626 / 0.666 / 0.689 / 0.667 | 0.29 / 0.05 / 0.24 / 0.45 |
| stagger (layer l starts at epoch 2(l-1)) | 71.88 | 74.16 | 0.01 | 64.84 | 0.628 / 0.664 / 0.680 / 0.645 | 0.18 / 0.12 / 0.35 / 0.53 |
| reinit (L1 alone 2 ep, resample L2-L4) | 71.38 | 73.90 | 0.03 | 65.00 | 0.628 / 0.664 / 0.683 / 0.644 | 0.18 / 0.16 / 0.31 / 0.54 |
| (reference) greedy-20 seed 0 | 72.20 | 76.24 | 0.03 | — | 0.628 / 0.685 / 0.743 / 0.804 | 0.18 / 0.08 / 0.23 / 0.28 |

Rule: best D4 val 74.40 (lowlr); none (74.30) and stagger (74.16) lie within 0.3 pt, and
the simplest tied candidate wins: **frozen B = none** (`frozen_B.txt`). The whole spread of
the four variants is 0.5 pt, against a 1.9 pt greedy-20 advantage on the same val split.
Following the protocol, no new B test runs were made; the B result is the step-2B kp_joint
n = 3 (D4 73.82 ± 0.37).

None of the three variants changes the symptom it was meant to fix: the L4 local head
still reaches only 0.64-0.67 train accuracy (greedy: 0.80), and the L4 filters stay much
closer to their initialisation (cosine 0.45-0.54) than in greedy training (0.28). So the
joint deficit is not explained by layer 1 moving too fast (lowlr), by upper layers
starting before the lower ones settle (stagger), or by upper layers starting from an
initialisation sampled on an untrained layer 1 (reinit).

**Budget caveat (review):** stagger and reinit were not budget-matched to plain joint. Under
stagger, layers 2-4 get only 18 / 16 / 14 epochs of filter updates, starting on an already
decayed cosine eta; under reinit, layers 2-4 get 18 epochs from a fresh initialisation. Both
therefore also cut the upper-layer budget. Only lowlr is matched.

## C. Two-layer local head (predeclared over the 4x4 grid): validation screen

| run (seed 0, val) | D2 val | D4 val | lam D4 | D4 shared val | local-head train acc L1-L4 | L1-L4 filter cosine to init |
|---|---|---|---|---|---|---|
| kp_joint none, 1-layer head (step 2B) | 71.80 | 74.30 | 0.03 | 65.38 | 0.628 / 0.664 / 0.686 / 0.652 | 0.18 / 0.09 / 0.26 / 0.50 |
| kp_joint none, 2-layer head (hidden 512) | 69.44 | **72.70** | 0.03 | 64.82 | 0.758 / 0.772 / 0.795 / 0.724 | 0.16 / 0.08 / 0.12 / 0.05 |

Rule: head2 wins only if it beats head1 by more than 0.3 pt; it loses by 1.6 pt, so
**frozen C = head1** (`frozen_C.txt`); no C test runs. The final frozen joint configuration
is therefore the step-2B kp_joint.

This is the most informative negative result of the step: the two-layer head fixes the
local-head underfitting (train accuracy 0.72-0.80, as high as greedy) and moves the upper
filters far from their initialisation, yet the features are *worse* for a linear probe
(-1.6 pt at D4, -2.4 at D2). Local-head fit is not the bottleneck; a stronger local
head lets each layer solve its local task inside the head instead of in the features that
the next layer and the probe see.

Descriptive (not used for any selection): the two-layer head on greedy-20, seed 0:

| run (seed 0) | D2 val | D2 test | D4 val | D4 test | local-head train acc L1-L4 | L1-L4 filter cosine to init |
|---|---|---|---|---|---|---|
| kp_greedy20, 1-layer head (step 2B) | 72.20 | 72.13 | 76.24 | 76.00 | 0.628 / 0.685 / 0.743 / 0.804 | 0.18 / 0.08 / 0.23 / 0.28 |
| kp_greedy20, 2-layer head | 70.58 | 70.37 | 76.12 | 75.50 | 0.758 / 0.800 / 0.881 / 0.903 | 0.16 / 0.07 / 0.13 / 0.02 |

Greedily (n = 1) the head fit is again much better (L4 0.90 vs 0.80). The probe is clearly
worse at D2 (-1.8); at D4 the drop (-0.5 test) is within seed spread. Its R2 gap is 7.35 at D2 and 7.21 at D4, so it
formally does not grow with depth (n = 1), but only because D2 drops more than D4; it is
below the 1-layer greedy arm at both depths.

## D. Fair DFA control

| dfa_joint eta (seed 0, val) | D2 val | D4 val | D4 shared val |
|---|---|---|---|
| 0.003 | — | 62.54 | 46.50 |
| 0.01 | — | 64.60 | 52.68 |
| 0.03 (step 2B run) | 65.14 | **65.52** | 54.36 |

Rule: best D4 val -> **frozen D eta = 0.03** (`frozen_D.txt`). Test: 64.35 / 64.72 / 65.69
(D4, seeds 0-2), mean 64.92 ± 0.69; D2 64.31 ± 0.34. KP joint beats tuned DFA joint by
+7.8 to +9.9 pt on every seed (G4 PASS). Caveat: the DFA optimum is at the top edge of
the predeclared grid (val rises monotonically with eta), so a larger eta might do somewhat
better; the grid was the one requested and predeclared. DFA also gains almost nothing from
depth (D2 64.31 -> D4 64.92) while joint DFA at D4 is 2.3 pt below greedy-5 dfa_std (67.25).

## All test runs (IF)

| run | D2 val | D2 test | D4 val | D4 test | lam D2/D4 | D4 probe train | shared test D1-D4 |
|---|---|---|---|---|---|---|---|
| t_kp_joint_s0 (2B) | 71.80 | 71.79 | 74.30 | 74.23 | 0.01/0.03 | 87.00 | 58.83/61.82/64.78/65.29 |
| t_kp_joint_s1 (2B) | 71.60 | 70.61 | 74.16 | 73.71 | 0.01/0.03 | 87.02 | 58.71/61.84/64.49/64.75 |
| t_kp_joint_s2 (2B) | 71.62 | 71.08 | 73.80 | 73.52 | 0.03/0.03 | 86.90 | 58.50/61.77/64.44/64.64 |
| t_kp_greedy20_s0 (2B) | 72.20 | 72.13 | 76.24 | 76.00 | 0.03/0.03 | 91.93 | 58.83/63.04/66.97/69.26 |
| x_kp_greedy20_s1 (2B post-hoc) | 72.12 | 71.76 | 76.10 | 75.71 | 0.01/0.03 | 91.59 | 58.70/63.13/66.97/69.03 |
| x_kp_greedy20_s2 (2B post-hoc) | 72.06 | 71.15 | 76.42 | 75.23 | 0.01/0.03 | 91.70 | 58.34/62.69/66.57/68.48 |
| t_dfa_joint_s0 (2B, eta 0.03) | 65.14 | 63.97 | 65.52 | 64.35 | 0.01/0.03 | 80.53 | 50.12/51.43/53.30/54.37 |
| t_dfa_joint_eta0.03_s1 | 64.90 | 64.32 | 65.64 | 64.72 | 0.01/0.03 | 80.58 | 49.70/51.06/53.35/55.01 |
| t_dfa_joint_eta0.03_s2 | 66.28 | 64.64 | 66.20 | 65.69 | 0.01/0.03 | 80.91 | 51.19/52.03/53.55/54.98 |
| t_kp_greedy20_head2_s0 (descriptive) | 70.58 | 70.37 | 76.12 | 75.50 | 0.03/0.03 | 97.50 | 59.26/62.20/66.26/68.41 |

## Interpretation

1. **Jointness costs about 1.8 pt at D4, and the cheap fixes do not recover it.** At equal
   per-layer updates, greedy-20 beats joint-20 on all three seeds. Slowing layer 1,
   staggering the start, or re-sampling the upper layers after a layer-1 warm-up all
   land within 0.5 pt of plain joint on val. What greedy has and joint lacks is a
   *stationary input* for each upper layer during its whole eta schedule; stagger and
   reinit only delay the start while layer 1 keeps moving. One untested hypothesis is that
   upper-layer updates partly cancel as the input distribution drifts. Distance from
   initialisation is weak evidence: the 1-layer-head joint variants keep L4 near init
   (cosine 0.45-0.54 vs 0.28 greedy), but joint with the 2-layer head moves L4 far from init
   (0.05) and still probes worse, and greedy and joint initialisations are sampled on
   different lower layers, so the cosine is not comparable across regimes.
2. **The local-head underfitting is a symptom, not the cause.** Giving each layer a
   two-layer local head (with its own KP feedback) raises local-head train accuracy to
   greedy levels but lowers probe accuracy. The local objective "make my own head
   accurate" is only loosely aligned with "make features a linear readout (or the next
   layer) can use"; a more expressive head weakens the pressure on the features.
3. **The locality gap is now ~7 pt at D4 (best arm, greedy-20) and still grows with
   depth** (+1.0 pt from D2 to D4 for greedy-20, +2.3 for joint). With R2-long at
   82.71 / 77.72, depth helps backprop +5.0 pt and local KP +2.7 (joint) to +4.0
   (greedy-20).
4. **Aligned feedback matters a lot in the joint regime.** Tuned joint DFA is 8.9 pt
   below joint KP at D4 and is worse than greedy DFA, so the KP feedback alignment is
   doing real work; DFA does not benefit from depth here.

## Caveats

- n = 3 seeds; the screens are seed 0 / val only, with a single 45k / 5k / 10k split.
- R2-long is n = 1 (seed 0), so the gaps carry R2's unknown seed variance.
- G2 uses the better of two arms on test (disclosed in the protocol); both are reported.
- Greedy-20 seeds 1-2 were run post hoc relative to step 2B (same code, same eta); they
  were fixed in this step's protocol before any step-2C run.
- Greedy-20 and joint-20 share per-layer update counts but not wall time or forward
  passes; greedy cannot run online in one pass, which is why joint was preferred.
- DFA eta optimum on the upper grid edge (see D).
- No augmentation; T = 4; widths 256; all as in step 2B.

## Deviations from the protocol

- None in the selection or test procedure. All three frozen files were written by the
  scripted rules before any test run that depends on them (B and C froze `none` and
  `head1`, so by protocol no new B or C test runs were made; D froze 0.03, so seed 0 is
  the step-2B test number and seeds 1-2 were run).
- The step-2B post-hoc greedy-20 results (`x_kp_greedy20_s{1,2}`) and the step-2B log are
  stored in `ref2b/` of the results folder; they were copied after the step-2C queue had
  started (the queue does not read them; only the summary does).
- The step-2C session that launched the queue was resumed by a fresh agent mid-run; the
  queue itself ran uninterrupted (no resumes from checkpoints were needed, no power waits).

## Files

- Protocol: `docs/experiments/team_cifar_joint_fix_protocol.md`
- Code: `src/snn/local_joint_fix.py` (variants, two-layer local head, greedy two-layer
  head), `scripts/run_joint_fix.py`, `scripts/run_joint_fix_queue.sh`,
  `scripts/select_joint_fix.py`, `scripts/summarise_joint_fix.py`,
  `tests/test_local_joint_fix.py` (13 tests with `tests/test_local_joint.py`, all pass);
  step-2B files copied unchanged: `src/snn/local_joint.py`, `scripts/run_joint_local.py`,
  `scripts/run_joint_queue.sh`, `scripts/select_joint_screen.py`,
  `scripts/summarise_joint_local.py`, `tests/test_local_joint.py`.
- Results: `docs/experiments/results/team_cifar_joint_fix/` (`results/`, `ref2a/`,
  `ref2b/`, `frozen_{B,C,D}.txt`, `progress.log`).

## Next steps (suggested)

1. Attack the non-stationarity directly while keeping one pass: per-layer eta schedules
   that restart when the layer below slows down, or a slow-moving (EMA / target) copy of
   the lower layers feeding the upper ones during joint training.
2. Change the local objective rather than the head capacity: e.g. a local head on a
   fixed random projection, or a similarity / predictive objective that rewards
   linearly separable features instead of an accurate private head.
3. Test DFA at eta 0.1 only if a stronger DFA control is needed for a claim; G4 already
   passes by ~9 pt.
4. Before VGG-scale work, decide whether greedy-20 (best, offline) or joint (online,
   1.8 pt worse) is the carried-forward local recipe; neither meets the 6-pt gap yet.

## Review

Adversarial reviewer verdict: **ACCEPT with corrections** (wording corrections applied above).
Verified: the protocol hash was logged first and the file is unchanged; frozen files predate
their tests; selection used seed-0 validation only; every number and gate recomputes from the
JSONs; the probe recipe is identical everywhere; all new variants are local (no cross-layer
signal). G1, G2 and G3 FAIL, G4 PASS. VGG-8 scaling and augmentation as the main next step are
NO-GO until a local arm reaches a D4 gap of at most 6 pt with no growth from D2 to D4 at n = 3.

