# Experiment 018 — competitive hidden assemblies on MNIST-14

> Review correction (27 September 2026): historical results below are retained,
> but the class-recovery probe is biased and does not establish intrinsic label
> accuracy. Test subset sizes and several causal interpretations also require
> correction. See [experiment 024 audit](024_local_classifier_review.md) before
> using these results to select an architecture or assess feasibility.

## Question

Can learned, winner-take-all hidden assemblies supply the selectivity that the
paired BCPNN decoder in experiment 017 lacked, under the same fixed MNIST-14
protocol?

## Method

The data protocol is unchanged from experiment 017: digits 0–2 are max-pooled
to binary 14×14 images; 1,000 training and 200 validation images per digit are
taken from canonical MNIST, followed by 1,000 held-out test images per digit.
Training inputs keep 75% of active pixels and validation/test cues keep 50%.

Each of `K` hidden assemblies owns an input prototype and a paired clean-output
prototype.  Normalized positive overlap between a corrupted cue and input
prototypes chooses one winner.  Only that winner updates both prototypes toward
the presented input and clean target.  Recall selects one winner and thresholds
its output prototype.  Digit labels are excluded from fitting and recall; they
are used only by the fixed external class-recovery evaluation.

The development screen crosses `K ∈ {16, 32, 64}` with output thresholds
`{0.4, 0.5, 0.6}`.  It freezes the best validation-F1 configuration before the
test run.  The predeclared gate is at least +0.05 F1 and +0.05 class recovery
over the frozen experiment-017 decoder (F1 0.635, class recovery 0.363).

Run the screen and confirmation with:

```sh
.venv/bin/python scripts/run_mnist14_competitive_assemblies.py
.venv/bin/python scripts/run_mnist14_competitive_assemblies.py --confirm
```

## Results

The screen selected 64 assemblies and threshold 0.4.  Its held-out test result
is F1 **0.830**, precision **0.816**, recall **0.857**, and class recovery
**0.780**.  This clears both predeclared gates and exceeds the fixed-protocol
nearest-training-image lookup (F1 0.728) and label-aware class prototype
(F1 0.718) reported in experiment 017.

The validation screen was stable around this choice: its best F1 was 0.833 for
64 assemblies at threshold 0.4; the frozen configuration confirmed at 0.830.
Thresholds of 0.5 and 0.6 traded recall for precision without improving F1.

## Interpretation and limit

The result supports structured competition at the hidden-assembly level.  It
does not show that assemblies represent digit classes: 64 assemblies can encode
multiple local shape families, and class labels play no role in their learning.
It is also still a **paired denoising** result, because the clean image is
available to the assembly's output prototype during learning.  It is not an
unsupervised image-memory result and should not be presented as one.

## Next test

Scale one axis at a time: either all ten MNIST digits at 14×14 or the current
three digits at a higher resolution.  Preserve held-out images, fixed cue
corruption, lookup/prototype baselines, and the paired-learning qualification.
For a scale-up, require test F1 within 0.05 of 0.830 and class recovery at least
0.75 before claiming the mechanism survives the larger setting.
