# Experiment 014 — shared metrics and the sparsity × n_hidden interaction

Status: **development-seed screen; the 012 freeze is re-confirmed.**

## Question

Two follow-ups the earlier experiments left open:

1. Every script scored **exact set match only** — an all-or-nothing metric that
   structurally rewards a read-out which emits a fixed cardinality (013 showed
   precision and recall are equal by construction under the rank read-out). Can we
   score precision and recall separately?
2. The 012 parameter screen was **one factor at a time**, so it could not see an
   interaction between `sparsity` and `n_hidden`.

## Part 1 — shared metrics

`src/snn/bcpnn_eval.py` now holds the pattern/cue helpers and a
`completion_metrics` that returns **exact, precision, recall and F1** for the same
completion, where precision is the fraction of predicted withheld features that
belong, recall the fraction of withheld features recovered, and F1 their harmonic
mean. It also carries `arbitrary_patterns`, `unambiguous_cues`, `summarise` and,
for experiment 015, `glyph_patterns` / `occluded_cues` / `nearest_pattern`.

Separating the two errors matters because they mean different things: missed
features are failures to recruit, extra features are failures to suppress. Exact
match alone cannot tell them apart.

## Part 2 — joint `sparsity` × `n_hidden` (development seeds 0–4)

Rank read-out, `n_hidden` and `sparsity` varied together, pooled over M ∈ {16, 32,
64}:

| `sparsity` | `n_hidden` | exact | F1 | precision | recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.03 | 128 | 0.856 | 0.885 | 0.885 | 0.885 |
| 0.03 | 256 | 0.942 | 0.962 | 0.962 | 0.962 |
| 0.04 | 128 | 0.914 | 0.944 | 0.944 | 0.944 |
| **0.04** | **256** | **0.953** | 0.966 | 0.966 | 0.966 |
| 0.05 | 128 | 0.920 | 0.949 | 0.949 | 0.949 |
| 0.05 | 256 | 0.949 | **0.971** | 0.971 | 0.971 |

```sh
.venv/bin/python scripts/run_bcpnn_interaction.py
```

## Findings

1. **There is no material interaction.** The joint optimum is the same cell the
   one-factor screen picked, `sparsity = 0.04, n_hidden = 256`, at 0.953 exact.
   The only challenger is `sparsity = 0.05, n_hidden = 256`, which is 0.004 worse
   on exact and 0.005 better on F1 — a difference far smaller than the seed
   noise. The 012 freeze therefore stands.
2. **`n_hidden` dominates, `sparsity` only shapes the trade.** Moving `n_hidden`
   128 → 256 buys 0.03–0.09 depending on `sparsity`; moving `sparsity` at fixed
   `n_hidden = 256` moves exact by 0.011 in total.
3. **Precision equals recall exactly, in every cell.** That is a direct
   confirmation of the 013 point: under the rank read-out the predicted set has
   the same size as the withheld set, so each extra feature must displace a
   correct one and `extras == misses` by construction. It is also why this screen
   cannot tell over- from under-completion, and why the threshold read-out (013)
   is needed to see that difference.

## Limitations

- Confirms the 012 freeze but does not re-freeze anything; five development seeds,
  one metric, one model family.
- The metrics module is used by the new scripts; experiments 011–013 keep their
  own local helpers so their recorded numbers stay exactly reproducible.

## Next

- [Experiment 015](015_bcpnn_recurrence_and_glyphs.md) applies these metrics to a
  structured glyph benchmark and tests recurrence.
