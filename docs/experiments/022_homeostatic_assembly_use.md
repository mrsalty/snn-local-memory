# Experiment 022 — homeostatic competitive-assembly use

> Review correction (27 September 2026): historical results below are retained,
> but the class-recovery probe is biased and does not establish intrinsic label
> accuracy. Test subset sizes and several causal interpretations also require
> correction. See [experiment 024 audit](024_local_classifier_review.md) before
> using these results to select an architecture or assess feasibility.

## Question

Can penalizing frequently winning assemblies during learning create a more
specialized competitive code and improve all-digit identity recovery?

## Method

The all-digit MNIST-14 protocol and 256-assembly, single-winner raw-overlap
model are unchanged from experiment 019. Each assembly tracks a local
exponentially decayed usage trace. During learning and recall, the overlap score
is reduced by `gain × log(relative recent use)`, favoring under-used assemblies.
The usage trace has rate 0.001. The validation screen crosses gains 0, 0.1,
0.25, 0.5, and 1.0 with output thresholds 0.3, 0.4, and 0.5.

It reports `exp(entropy(usage))` as the effective number of recently used
assemblies. The gate remains F1 at least 0.780 plus a material improvement over
0.457 class recovery before a held-out confirmation.

```sh
.venv/bin/python scripts/run_mnist14_homeostatic_assemblies.py
```

## Result

The homeostatic mechanism balances use exactly as intended: effective assembly
use rises from **208.5** (no penalty) to **230.2**, **241.1**, **248.5**, and
**252.8** as gain increases. But it does not improve identity recovery. The
best nonzero-gain class recovery is **0.442** (gain 0.1, threshold 0.5), below
the unadapted 0.457 reference, while F1 falls from 0.805 to 0.803. Larger gains
further reduce both metrics; gain 1.0 at threshold 0.5 reaches F1 0.776.

No nonzero-gain configuration meets the validation gate, so none is evaluated
on held-out test images.

## Interpretation

Unequal assembly use was not the operative cause of the identity errors. Making
use nearly uniform removes some useful prevalence structure: generic assemblies
are not merely pathological monopolists, and forcing rarer assemblies to win
introduces poorer matches. The result rejects this direct global use penalty as
the next selectivity mechanism.

## Next test

The benchmark needs a representation that separates digit families before
associative recall. A disciplined next step is a local learned input transform
or receptive-field feature population, evaluated separately from the existing
paired decoder. It must retain the raw-pixel baseline, held-out cues, and
identity metric so representation improvement is not mistaken for decoder
tuning.
