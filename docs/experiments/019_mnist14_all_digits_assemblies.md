# Experiment 019 — all-digit MNIST-14 competitive assemblies

> Review correction (27 September 2026): historical results below are retained,
> but the class-recovery probe is biased and does not establish intrinsic label
> accuracy. Test subset sizes and several causal interpretations also require
> correction. See [experiment 024 audit](024_local_classifier_review.md) before
> using these results to select an architecture or assess feasibility.

## Question

Does the competitive-assembly mechanism from experiment 018 survive scaling
from MNIST digits 0–2 to all ten digits without changing image resolution,
occlusion, or the paired-learning setup?

## Method

The image representation and cue protocol are unchanged: MNIST images are
max-pooled to binary 14×14, training inputs retain 75% of active pixels, and
validation/test cues retain 50%.  Each digit contributes 1,000 training images,
200 validation images, and 1,000 held-out test images.  Thus the learner sees
10,000 train images and is evaluated on 10,000 test images.

Each configuration uses the winner-only input/output prototype learner from
experiment 018.  To retain approximately five online presentations per training
example as in that experiment, each fit uses 50,000 presentations.  Development
crosses 128, 256, and 512 assemblies with output thresholds 0.3, 0.4, and 0.5.
F1 is the primary selection measure and class recovery breaks an F1 tie.  The
predeclared scale gate from experiment 018 is test F1 at least 0.780 (within
0.05 of 0.830) and class recovery at least 0.75.

```sh
.venv/bin/python scripts/run_mnist14_all_digits_assemblies.py
.venv/bin/python scripts/run_mnist14_all_digits_assemblies.py --confirm
```

## Results

Validation ties at F1 0.810 for 128 and 256 assemblies at threshold 0.4; 256
assemblies has the stronger class-recovery tie-break (0.448 versus 0.441), so it
is frozen.  Its held-out result is F1 **0.807**, precision **0.792**, recall
**0.836**, and ten-way class recovery **0.457**.

The mechanism therefore clears the pixel-F1 part of the scale gate but fails
the class-recovery part by a wide margin.  Increasing capacity to 512 assemblies
does not help the validation F1 (best 0.800) or class recovery (best 0.424).

## Interpretation

The paired output prototypes continue to reconstruct local stroke structure
well across ten digits, but the assembly chosen from a half-occluded cue is not
selective enough for robust ten-way identity recovery.  Since labels are absent
from the learner, this is not a classification failure in the usual supervised
sense; it is evidence that one winner over the current cue similarity is too
coarse a retrieval mechanism at this scale.

This is a meaningful negative scale result, not a basis for claiming that the
competitive mechanism generalizes its identity-memory advantage to all digits.
As in experiment 018, clean targets are clamped during learning, so the result
remains paired denoising rather than unsupervised memory.

## Next test

Before raising image resolution, test a local mechanism aimed specifically at
cue selectivity: for example, multiple sparse assembly winners with a learned
local inhibitory normalization, evaluated against this same all-digit protocol.
Predeclare that it must preserve F1 at least 0.780 while materially improving
class recovery over 0.457; retain train-only lookup and prototype baselines in
the comparison report.
