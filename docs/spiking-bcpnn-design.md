# Spiking BCPNN — design note

Status: **step 1 implemented; rule-level bridge still open.** This follows
experiment [006](experiments/006_bcpnn_rate_baseline.md), which established that
the BCPNN log-ratio association rule recovers all eight grid patterns from
two-feature cues at the rate level. Recommended step 1 — the modular spiking
BCPNN on the eight grid patterns — is now implemented and measured in
[experiment 007](experiments/007_bcpnn_spiking.md) (cue-time 48/48, post-cue
persistence 48/48). The open problem that remains is carrying that rule into the
spiking LIF graph (steps 2–3 below).

## What 006 established

`fit()` learns a marginal activity probability `p_i` per feature and a joint
probability `p_ij` per pair from the eight full patterns, then derives the
effective coupling `W_ij = log(p_ij / (p_i p_j))`. `recall()` clamps the two cue
features and iterates `sigmoid(bias + W·activity)`.

On the 4×4 grid task, every feature appears in exactly two of eight patterns
(`p_i = 1/4`). Two features in the same row or column co-occur in exactly one
pattern (`p_ij = 1/8`), so `W = ln 2 ≈ 0.69`. Two features that never co-occur
have `p_ij ≈ 0`, so `W ≈ −11.0`. Recall is exact on all 48 two-feature cues
(`exact_completion = 1.0`).

The signed weight is the heart of the rule: the positive term recruits the two
withheld features of a cued pattern, while the negative term suppresses the
other twelve features. Every positive-only rule tried so far failed for want of
exactly this negative term — symmetric Hebbian (001) and its homeostatic scaling
(002) saturate to global activation, and covariance (004) is silent at every
selective setting.

## The bridge problem

The current M1–M3 graph cannot store a signed E→E coupling:

- Edge signs are enforced by source identity in `Synapses.validate_weight_values`:
  weights sourced from E cells must be non-negative; weights sourced from I cells
  must be non-positive.
- Plastic E→E weights are bounded `[0, 8]` mV; E→I `[0, 16]` mV; plastic I→E
  `[−8, −0.5]` mV (see `PlasticityParameters`).

`log(p_ij / (p_i p_j))` therefore splits into a positive part, which has a place
to go on E→E, and a negative part, which has none. The negative part is the
selectivity term: it is what distinguishes a BCPNN storage pattern from the
positive-only saturation failure. Dropping it would reduce BCPNN to the same
non-selective rule the project has already falsified.

There are three distinct ways to give a spiking network a negative effective
coupling between two excitatory assemblies, and they sit at different levels of
analysis:

1. **Inhibitory mediation (E/I motif).** A source assembly drives an interneuron
   strongly and that interneuron inhibits the target assembly, contributing a net
   negative effective coupling. This needs interneurons whose E→I and I→E
   connectivity is *aligned with* the feature assemblies. The random graph
   (fan-in 40 E + 10 I per target) does not provide that alignment, and
   experiment 005 tried to let it emerge through local E→I/I→E learning but
   stayed silent at the feature threshold.
2. **Relax the M1 sign contract.** Allow genuinely negative E→E weights, or add a
   dedicated inhibitory contact per excitatory pair. This changes `network.py`
   and `plasticity.py` invariants, not a drop-in rule, and must re-run every
   sign/degree/duplicate check.
3. **Change the architecture to one that owns competition.** The published
   spiking BCPNNSim uses modular populations with local winner-take-all
   competition as its built-in negative-pressure mechanism; it never needs to
   hand-place negative E→E couplings because inhibition is structural.

These are separate investigations and should not be conflated, matching the
literature review's "architecture change vs. rule-level insertion" split.

## Recommended next steps

1. *(Architecture track — first.)* Reproduce the modular spiking BCPNNSim on the
   eight grid patterns, unchanged except for the pattern source and evaluation,
   and score cue-time completion and autonomous post-cue persistence separately.
   This answers whether the full architecture performs our task independent of
   any rule-level access to the LIF graph. **Implemented in
   [experiment 007](experiments/007_bcpnn_spiking.md): cue-time 48/48 and
   post-cue persistence 48/48 on the eight grid patterns.**
2. *(Rule-level adaptation — only if the existing LIF graph must be retained.)*
   One explicit adaptation: realize signed couplings through the E/I motif above —
   assembly-aligned E→I and I→E contacts — and compare E→E-only, I-only,
   combined, no-update, schedule-scrambled, shuffled-weights and no-recurrence
   arms, mirroring the control set used in 001 and 005.
3. Do not introduce raw negative E→E weights as a special case without
   revisiting the M1 sign contract explicitly and re-running its invariants.

## Controls and gating

- Use development seeds for screens; freeze one setting before any fresh
  confirmation seed. Seeds 100–119 are spent by experiments 001–003.
- A recall of zero at the feature threshold is not a success even if the false
  positive rate falls — the two must be reported together.
- Any architecture change must separate "recall came from the BCPNN rule" from
  "recall came from added competition" by running the paired control arms.

## Open questions

- Can an interneuron be reliably aligned to a single assembly without changing
  the existing 40 E + 10 I random fan-in, or does the inhibitory motif require a
  topology change that is itself the variable under test?
- At what multiplicative scaling do the log-odds couplings (range ≈ [−11, 0.69])
  map into the `[0, 8]` mV E→E and `[−8, −0.5]` mV I→E operating ranges without
  clipping away the selectivity term?
- Does recall need post-cue persistence, or is cue-time completion the correct
  first success criterion for the spiking adaptation?