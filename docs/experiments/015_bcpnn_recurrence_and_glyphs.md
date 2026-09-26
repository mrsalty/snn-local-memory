# Experiment 015 — recurrence, and a structured glyph benchmark

Status: **development result; recurrence is a negative result and the structured
benchmark does not yet favour the model.**

## Question

Two of the four follow-ups raised after 013:

1. **Recurrence** — completion is currently feed-forward. Does adding recurrent
   hidden coupling (attractor cleanup) help?
2. **A real benchmark** — everything so far used random k-of-n patterns. Can the
   model handle a *structured* task?

## Part 1 — recurrence (negative result)

Two forms were tested with the 012 setting (`n_hidden=256`), on arbitrary 4-of-16
patterns, unambiguous cues, development seeds 0–2:

- **recall-time only** — learn a hidden-hidden joint trace from co-activity across
  presentations and iterate the hidden dynamics at recall.
- **training-time** — the hidden state settles *within* each presentation, so the
  traces are learned from the recurrent dynamics themselves.

Exact completion and F1:

| training settle steps | recall steps | exact | F1 |
| ---: | ---: | ---: | ---: |
| 1 (off) | 1 (off) | **0.872** | **0.926** |
| 1 (off) | 3 | 0.706 | 0.755 |
| 3 | 1 | 0.064 | 0.275 |
| 3 | 3 | 0.064 | 0.275 |

**Both forms hurt.** Recall-time recurrence costs 0.166 exact; training-time
recurrence collapses the model to 0.064. The likely cause is that the recurrent
term is learned from *how often hidden units co-fire across presentations*, which
pulls the settled code toward the population's average activation rather than
toward the specific stored pattern. Recurrence was therefore **not productionized**;
adding dead complexity to the model would not be honest.

Note the 0.872 baseline here reproduces the production model's score on
unambiguous cues at `n_hidden=256`, which cross-checks the prototype against the
released code.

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
| nearest (lookup) | 0.000 | 0.000 | 0.000 |
| feature unit (007) | 0.100 | 0.220 | 0.340 |
| **sparse (011/013)** | **0.160** | **0.360** | **0.440** |

Pixel-set F1:

| model | keep 0.4 | keep 0.6 | keep 0.8 |
| --- | ---: | ---: | ---: |
| nearest (lookup) | 0.563 | 0.756 | 0.878 |
| feature unit (007) | **0.865** | **0.904** | **0.930** |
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

## Findings

1. **The sparse model recovers more pixels exactly than either baseline** at every
   occlusion level (0.16/0.36/0.44 versus 0.10/0.22/0.34 for 007). Its completion
   advantage survives the move to structured data.
2. **But it is the worst of the three at identifying the glyph.** The trivial
   lookup baseline reaches 0.64/0.78/0.90, the sparse model only 0.30/0.42/0.50,
   and the feature-unit model beats it at 0.52/0.60/0.64. This is a decisive
   negative for the "real scenario" claim: pixel-level completion is not the same
   capability as class identification, and on this task the advantage does not
   transfer.
3. **The model over-completes here.** Precision 0.77–0.87 against recall 0.93–0.97:
   it emits too many pixels. The read-out threshold was frozen at −1.0 for the
   4-of-16 task, and 013 already showed the threshold does not transfer
   automatically between conditions; it needs re-screening per task.
4. **The sparse code's advantage over 007 does not appear on structured data.** On
   F1 the feature-unit model is marginally ahead (0.930 versus 0.913 at
   keep = 0.8). The large gain 011 measured came from random, weakly overlapping
   patterns; overlapping strokes are a different regime.

## Limitations

- Ten glyphs, 25 pixel features: a small benchmark. A real dataset (occluded
  MNIST-scale digits) would need an input-encoding step and a data dependency the
  project does not currently carry.
- One read-out threshold, transferred from another task and not re-screened here.
- Five occlusion seeds, one model family, one glyph font.

## Why this result is useful

It separates two capabilities that were previously conflated. The model is
genuinely better at **reconstructing the stored pattern** and genuinely worse at
**naming the class**. A real application needs the second. Before any further
scaling the open question is now specific: *why does the completed pixel set not
land on the correct stored glyph, and can the read-out be made class-consistent?*

## Next

- Re-screen the read-out threshold for this task and check whether a per-task
  calibration closes the precision/recall gap.
- Investigate the identification failure directly: read-out calibration, or does
  the hidden code fail to separate overlapping glyphs?
- Add an input-encoding step so a genuine image dataset can be used.

## References

- [Experiment 013 — cardinality-free read-out](013_k_free_readout.md)
- [Experiment 014 — shared metrics and interaction](014_bcpnn_metric_and_interaction.md)

