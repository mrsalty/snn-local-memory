# Experiment 020 — information-weighted assembly selection

> Review correction (27 September 2026): historical results below are retained,
> but the class-recovery probe is biased and does not establish intrinsic label
> accuracy. Test subset sizes and several causal interpretations also require
> correction. See [experiment 024 audit](024_local_classifier_review.md) before
> using these results to select an architecture or assess feasibility.

## Question

Can a winner rule that discounts common cue pixels improve ten-way identity
recovery over the overlap-based all-digit result in experiment 019?

## Method

All data, corruptions, paired clean-output learning, 50,000 presentations, and
the 128/256/512-assembly by 0.3/0.4/0.5-threshold validation screen are unchanged
from experiment 019.  Only the winner score changes.  For an active cue pixel
`i`, an assembly receives `log(p(i | assembly) / p(i))`: it is rewarded when the
pixel is more prevalent in that assembly than in the overall corrupted training
input.  The sum over the cue chooses one winner.

The validation gate is unchanged: F1 at least 0.780 and class recovery at least
0.75 are required before any held-out test confirmation.

```sh
.venv/bin/python scripts/run_mnist14_all_digits_assemblies.py --selection information
```

## Result

The intervention fails validation. Its best F1 is **0.699** (128 assemblies,
threshold 0.3), below the 0.780 gate, with class recovery **0.103**, essentially
ten-way chance.  The highest class-recovery cell (0.155 at 128 assemblies and
threshold 0.5) has still lower F1 (0.678). No configuration is therefore frozen
for held-out test evaluation.

## Interpretation

Discounting common pixels alone is not a benign selectivity improvement here.
With partial binary cues, the log-enrichment score can heavily penalize assemblies
that have not accumulated a cue pixel while allowing unstable winner assignment.
The result is substantially worse in both reconstruction and identity recovery.
It rules out this direct information-score substitution, not the broader idea of
local competition.

## Next test

Keep the validated overlap score and test sparse *multiple* winners with local
inhibitory normalization. Screen the number of winners separately from output
threshold, preserve the held-out protocol, and require validation F1 at least
0.780 plus a material improvement over 0.457 class recovery before confirmation.
