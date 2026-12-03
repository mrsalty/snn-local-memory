# Experiment 023 — learned local receptive-field inputs

> Review correction (27 September 2026): historical results below are retained,
> but the class-recovery probe is biased and does not establish intrinsic label
> accuracy. Test subset sizes and several causal interpretations also require
> correction. See [experiment 024 audit](024_local_classifier_review.md) before
> using these results to select an architecture or assess feasibility.

## Question

Can an unsupervised local patch representation make the competitive decoder more
selective on all ten MNIST-14 digits than its raw-pixel input?

## Method

The image split, corruptions, paired clean-output targets, and 256-assembly
decoder are unchanged from experiment 019. Before decoder learning, a local
competitive encoder learns 3×3 patch prototypes from corrupted training inputs
only. Patches are sampled on a stride-two grid (36 locations); each location
activates one of 4, 8, or 16 learned codes. This produces a sparse
location-by-code input to the decoder. Digit labels are not used in encoder or
decoder learning.

The validation screen crosses codebook sizes 4, 8, and 16 with output
thresholds 0.3, 0.4, and 0.5. It retains the F1 ≥ 0.780 and class-recovery
improvement gate before any held-out confirmation.

```sh
.venv/bin/python scripts/run_mnist14_receptive_field_assemblies.py
```

## Result

The local code does not improve the raw-pixel reference. The best validation
cell is four codes at threshold 0.3, with F1 **0.792** and class recovery
**0.264**. The highest class-recovery value is **0.325** (four codes,
threshold 0.5), still far below the raw-input reference of 0.457 and with F1
0.777. No configuration meets the gate, so none is evaluated on test images.

## Interpretation

The small hard patch code loses useful within-patch detail and makes the decoder
less selective rather than more selective. It is a genuine input-representation
change—not another output readout adjustment—but this particular local,
single-code quantization is too lossy for the task.

The broader conclusion is narrower than "features do not help": a learned
representation needs to preserve more spatial detail or use a richer sparse
code before it can be judged against raw pixels.

## Next test

Do not further tune this hard patch code. If representation learning remains in
scope, test a spatially local *multi-feature* code that preserves continuous
patch evidence (rather than one code per patch), with a fixed representation
capacity and the same held-out benchmark. Alternatively, stop architecture
search here and report the raw-pixel competitive assembly as the best validated
prototype result.
