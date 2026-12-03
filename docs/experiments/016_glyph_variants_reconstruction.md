# Experiment 016 — held-out glyph variants and paired reconstruction

Status: **development screen plus fresh-seed confirmation; reconstruction helps,
but does not beat a label-aware lookup.**

## Question

The experiment 015 glyph task stored and tested the same ten clean templates. A
nearest-template lookup therefore had direct access to every correct answer. Can a
model trained on noisy, shifted glyph variants reconstruct a clean digit from a
held-out variant better than an existing sparse BCPNN read-out?

## Design

For each clean 5×5 digit glyph, training receives 12 variants with a random
one-pixel shift, 12% active-pixel dropout, and 2% added pixel noise. Each variant
is paired with its clean source glyph. Test inputs are five variants per glyph
drawn from a disjoint seed, then further occluded at keep ∈ {0.4, 0.6, 0.8}.

Three methods see the same training variants:

- **Lookup** — choose the training input with greatest cue overlap and return its
  paired clean glyph. This is a strong, label-aware baseline.
- **Sparse BCPNN** — the existing 012/013 model trained on noisy inputs, whose
  ordinary read-out predicts pixels directly.
- **Paired reconstruction BCPNN** — a new input→hidden and hidden→output model.
  Both paths use local BCPNN marginal/joint traces, but the output path learns
  from the clean paired target while the hidden code is driven by the noisy input.

The paired model is a **denoising association experiment**, not unsupervised
representation learning: clean targets are supplied during training. It tests
whether a separate learned decoder fixes the current model's failure to map a
corrupted input back to a clean prototype.

## Learning claim and frozen task contract

The claim tested here is deliberately narrow: **local BCPNN associations can
learn to map a corrupted glyph input to a paired clean glyph output.** During
training, both the corrupted input and clean target are clamped. The hidden code
is driven by the input and every encoder/decoder trace is updated from activity
at its two endpoints. This is supervised paired denoising; it does not test
whether the system discovers invariant visual features without clean targets.

The task contract was fixed before selecting model parameters:

- 12 training variants per glyph, each with a shift of at most one pixel, 12%
  active-pixel dropout, and 2% added-pixel noise;
- five disjoint test variants per glyph, further occluded at keep = 0.4, 0.6,
  and 0.8;
- F1 pooled over all three occlusion levels is the selection metric;
- lookup remains label-aware and can only search training variants.

```sh
.venv/bin/python scripts/run_bcpnn_glyph_variants.py
.venv/bin/python scripts/run_bcpnn_glyph_variants.py --confirm
```

## Development screen (seeds 0–4)

| model | exact | F1 | precision | recall | glyph identification |
| --- | ---: | ---: | ---: | ---: | ---: |
| lookup | **0.341** | **0.771** | **0.766** | 0.786 | **0.341** |
| sparse BCPNN | 0.007 | 0.522 | 0.521 | 0.565 | 0.100 |
| paired reconstruction | 0.049 | 0.738 | 0.708 | **0.801** | 0.176 |

## Confirmation (fresh seeds 500–519)

| model | exact | F1 | precision | recall | glyph identification |
| --- | ---: | ---: | ---: | ---: | ---: |
| lookup | **0.368** | **0.786** | **0.784** | 0.797 | **0.368** |
| sparse BCPNN | 0.005 | 0.505 | 0.519 | 0.534 | 0.112 |
| paired reconstruction | 0.069 | 0.747 | 0.709 | **0.819** | 0.174 |

## Parameter screen and freeze

The original paired decoder parameters were inherited from the sparse model. A
development screen varied hidden units {128, 256}, target sparsity {0.03, 0.04,
0.05}, and output threshold {−2, −1, 0}, with the task contract above held
constant. The best development F1 was 0.754 at `n_hidden=128`,
`sparsity=0.03`, and `readout_threshold=0`.

That setting was frozen before the fresh confirmation range. It confirms at F1
0.748, precision 0.767, recall 0.746, and exact 0.045. It does not materially
improve the initial `n_hidden=256`, threshold −1 result (F1 0.747), but it gives
a simpler, balanced default rather than selecting a high-recall over-completing
read-out.

```sh
.venv/bin/python scripts/run_bcpnn_reconstruction_screen.py
.venv/bin/python scripts/run_bcpnn_reconstruction_screen.py --confirm
```

## Findings

1. **A dedicated decoder is a clear improvement over reusing the input read-out.**
   Paired reconstruction raises confirmed F1 from 0.505 to 0.747 and recall from
   0.534 to 0.819. The development result reproduces on the fresh range.
2. **The decoder is still less selective than lookup.** Its lower precision
   (0.709 versus 0.784) and exact recovery (0.069 versus 0.368) show that it
   returns too many plausible pixels and does not consistently choose one digit.
3. **The benchmark is now a real generalization test.** Test variants are not in
   training, so lookup cannot return the observed input verbatim. It remains a
   useful strong comparator because it is allowed to use each training variant's
   paired clean target.

## Limitations

- The glyph family is still tiny: one font, ten classes, and synthetic shifts and
  corruption rather than natural handwriting.
- The paired decoder receives a clean training target. It is not evidence that
  unsupervised local plasticity alone learns invariant visual representations.
- The frozen setting is selected from one small development screen and one
  confirmation block. It is a baseline for the next experiment, not a final
  architecture.

## Next

- Add hidden competition or assembly-specific inhibition to reduce decoder false
  positives, with a decoder-only ablation.
- Build a real train/validation/test image pipeline with a frozen corruption
  protocol and the paired-denoising claim kept explicit.
- Move to a multi-font or MNIST-scale benchmark using the frozen decoder as the
  baseline; it must at least retain its improvement over the original sparse
  read-out.

## References

- [Experiment 015 — recurrence and glyph benchmark](015_bcpnn_recurrence_and_glyphs.md)
- Ravichandran, N., Lansner, A. & Herman, P. (2024). [Spiking representation
  learning for associative memories](https://doi.org/10.3389/fnins.2024.1439414).
