# Experiment 015 — recurrence, and a structured glyph benchmark

Status: **reproducible development result; training-time recurrence fails and the
structured benchmark does not favour the model.**

## Question

Two of the four follow-ups raised after 013:

1. **Recurrence** — completion is currently feed-forward. Does adding recurrent
   hidden coupling (attractor cleanup) help?
2. **A real benchmark** — everything so far used random k-of-n patterns. Can the
   model handle a *structured* task?

## Part 1 — recurrence (negative result)

Two forms are now tested with the 012 setting (`n_hidden=256`), on 32 arbitrary
4-of-16 patterns, unambiguous cues, development seeds 0–2:

- **recall-time only** — learn a hidden-hidden joint trace from co-activity across
  presentations and iterate the hidden dynamics at recall.
- **training-time** — the hidden state settles *within* each presentation, so the
  traces are learned from the recurrent dynamics themselves.

The original note reported recurrence results from an uncommitted prototype, so
those numbers could not be replayed. `run_bcpnn_recurrence_screen.py` now defines
the hidden-hidden BCPNN joint trace and the settling update explicitly. It is a new
development screen, not a claim that it duplicates the unavailable prototype.

Exact completion and F1 from the reproducible screen:

| training settle steps | recall steps | exact | F1 |
| ---: | ---: | ---: | ---: |
| 1 (off) | 1 (off) | 0.967 | 0.982 |
| 1 (off) | 3 | **0.983** | **0.992** |
| 3 | 1 | 0.007 | 0.290 |
| 3 | 3 | 0.015 | 0.296 |

**Training-time recurrence fails sharply.** Giving the hidden state three settling
updates while learning collapses exact completion to 0.007–0.015. In contrast,
three recall-time updates after ordinary feed-forward training increase exact
completion from 0.967 to 0.983 on these development seeds. This split suggests the
learned recurrent trace is usable as recall cleanup but destabilizes code formation
when it shapes every training presentation.

The recall-time gain is only 0.016 on three development seeds. It needs a frozen
protocol and fresh-seed confirmation before changing the sparse model.

```sh
.venv/bin/python scripts/run_bcpnn_recurrence_screen.py
```

## Part 2 — structured glyph-occlusion benchmark

A more realistic task than random subsets: **ten digit glyphs on a 5×5 pixel grid**
(25 pixel features). Active pixels cluster into strokes, the glyphs overlap
heavily, and cues are formed by **occluding** a fraction of the active pixels. This
is closer to the occlusion-completion task the published system reports, and unlike
random patterns it needs the cardinality-free read-out from 013 because glyphs have
different pixel counts.

Models compared: a **nearest-stored-glyph** lookup (trivial baseline), the
**feature-unit** model (007), and the **sparse-code** model (011/013) with the
frozen threshold read-out (`readout_threshold = -1.0`). Five occlusion seeds per
cell; metrics now include precision/recall/F1 from 014.

Exact pixel-set recovery:

| model | keep 0.4 | keep 0.6 | keep 0.8 |
| --- | ---: | ---: | ---: |
| **nearest (lookup)** | **0.640** | **0.780** | **0.900** |
| feature unit (007) | 0.100 | 0.220 | 0.340 |
| sparse (011/013) | 0.160 | 0.360 | 0.440 |

Pixel-set F1:

| model | keep 0.4 | keep 0.6 | keep 0.8 |
| --- | ---: | ---: | ---: |
| **nearest (lookup)** | **0.912** | **0.951** | **0.984** |
| feature unit (007) | 0.865 | 0.904 | 0.930 |
| sparse (011/013) | 0.836 | 0.888 | 0.913 |

Glyph identification — does the predicted set's nearest stored glyph match the
source glyph:

| model | keep 0.4 | keep 0.6 | keep 0.8 |
| --- | ---: | ---: | ---: |
| **nearest (lookup)** | **0.640** | **0.780** | **0.900** |
| feature unit (007) | 0.520 | 0.600 | 0.640 |
| sparse (011/013) | 0.300 | 0.420 | 0.500 |

```sh
.venv/bin/python scripts/run_bcpnn_glyph_benchmark.py
```

## Read-out calibration check

The transferred threshold was then screened on the five development occlusion
seeds, pooling all keep levels. Threshold −1 has the best F1 (0.879), balancing
precision 0.830 against recall 0.948; higher thresholds reduce the extra pixels
but discard too many true pixels.

| threshold | exact | F1 | precision | recall | mean set size |
| ---: | ---: | ---: | ---: | ---: | ---: |
| −3 | 0.293 | 0.788 | 0.682 | 0.997 | 19.43 |
| −2 | 0.320 | 0.836 | 0.747 | 0.989 | 17.01 |
| **−1** | **0.320** | **0.879** | 0.830 | 0.948 | 14.08 |
| 0 | 0.207 | 0.870 | **0.925** | 0.830 | 10.91 |
| +1 | 0.167 | 0.744 | **0.973** | 0.620 | 7.62 |

The existing −1 threshold is therefore frozen for this task too. It confirms on
fresh seeds 500–519 at exact 0.300, F1 0.869, precision 0.816, recall 0.946,
identification 0.400 and mean set size 14.33. Calibration does not close the
lookup gap or solve the identification failure.

```sh
.venv/bin/python scripts/run_bcpnn_glyph_readout_screen.py
.venv/bin/python scripts/run_bcpnn_glyph_readout_screen.py --confirm
```

## Findings

1. **The sparse model does not beat a stored-pattern lookup on structured
   completion.** The lookup returns the correct pixel set whenever it identifies
   the source glyph, giving 0.64/0.78/0.90 exact recovery, compared with the sparse
   model's 0.16/0.36/0.44. An earlier table mistakenly scored the partial cue for
   this baseline's completion metric while scoring its looked-up glyph for
   identification.
2. **It is also the worst of the three at identifying the glyph.** The trivial
   lookup baseline reaches 0.64/0.78/0.90, the sparse model only 0.30/0.42/0.50,
   and the feature-unit model beats it at 0.52/0.60/0.64. This is a decisive
   negative for the "real scenario" claim.
3. **The model over-completes here.** Precision 0.77–0.87 against recall 0.93–0.97:
   it emits too many pixels. The glyph-specific screen retains the −1 threshold
   because it has the best F1, but its fresh-seed precision remains only 0.816
   against recall 0.946; scalar calibration alone cannot resolve the imbalance.
4. **The sparse code's advantage over 007 does not appear on structured data.** On
   F1 the feature-unit model is marginally ahead (0.930 versus 0.913 at
   keep = 0.8), and both trail the lookup. The large gain 011 measured came from
   random, weakly overlapping patterns; overlapping strokes are a different regime.

## Limitations

- Ten glyphs, 25 pixel features: a small benchmark. A real dataset (occluded
  MNIST-scale digits) would need an input-encoding step and a data dependency the
  project does not currently carry.
- The threshold screen uses only five development seeds, with one 20-seed
  confirmation block.
- Five occlusion seeds, one model family, one glyph font.

## Why this result is useful

It shows that a simple stored-pattern lookup remains the stronger method on this
small structured task. The sparse model still makes a useful comparison against
the feature-unit architecture, but its apparent completion lead over lookup was a
measurement error. Before any further scaling, test whether task-specific read-out
calibration closes the precision/recall gap and whether the hidden code separates
overlapping glyphs.

## Next

- Freeze the recall-time recurrence protocol and confirm its small development
  gain on fresh seeds before integrating it with the sparse model.
- Inspect the hidden-code separation and per-glyph error profiles: calibration did
  not solve the identification failure.
- Add an input-encoding step so a genuine image dataset can be used.

## References

- [Experiment 013 — cardinality-free read-out](013_k_free_readout.md)
- [Experiment 014 — shared metrics and interaction](014_bcpnn_metric_and_interaction.md)
