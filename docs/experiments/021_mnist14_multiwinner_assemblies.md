# Experiment 021 — sparse multi-winner assembly recall

> Review correction (27 September 2026): historical results below are retained,
> but the class-recovery probe is biased and does not establish intrinsic label
> accuracy. Test subset sizes and several causal interpretations also require
> correction. See [experiment 024 audit](024_local_classifier_review.md) before
> using these results to select an architecture or assess feasibility.

## Question

Can combining a small, locally normalized set of top assemblies improve ten-way
identity recovery while retaining the all-digit pixel reconstruction quality?

## Method

The learner is unchanged from experiment 019: 256 assemblies, raw normalized
overlap, 50,000 presentations, 10,000 training images, and the same corrupted
inputs. At recall, the top `k` assemblies by overlap are selected; their scores
are normalized with a local softmax and their clean-output prototypes are mixed
before thresholding. The screen crosses `k ∈ {1, 2, 4, 8}` with thresholds
`{0.3, 0.4, 0.5}` on the fixed all-digit validation split.

The gate is unchanged: F1 must remain at least 0.780 and class recovery must
materially improve over the experiment-019 single-winner result (0.457) before
any held-out confirmation.

```sh
.venv/bin/python scripts/run_mnist14_multiwinner_assemblies.py
```

## Result

Multiple winners improve pixel reconstruction: the best validation F1 is
**0.834** at four winners and threshold 0.4, compared with 0.810 for the
single-winner comparison cell. But its class recovery is only **0.397**. The
highest multi-winner class recovery is **0.456** (two winners, threshold 0.5),
essentially unchanged from the 0.457 single-winner reference.

No cell satisfies the identity-improvement gate, so no setting is frozen or
evaluated on the held-out test split.

## Interpretation

The mixture restores more target strokes, which explains the higher recall and
F1, but it also blends evidence from similar digit families. That makes a
plausible reconstruction more likely without making its identity less ambiguous.
Sparse top-k output mixing is therefore a pixel-completion improvement, not a
solution to ten-way cue selectivity.

## Next test

The remaining issue is the representation used to select assemblies. Before
adding more output mixing, test a local, learned *competitive code*: apply
homeostatic assembly-use adaptation during learning so generic assemblies cannot
win most cues, then keep single-winner recall. Report assembly-use concentration,
per-digit confusions, F1, and class recovery under the same held-out protocol.
