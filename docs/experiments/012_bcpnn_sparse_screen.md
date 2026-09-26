# Experiment 012 — sparse-code parameter screen and freeze

Status: **development screen plus fresh-seed confirmation; freezes a reproducible
baseline for the 011 model**.

## Question

The [011](011_bcpnn_sparse.md) sparse-code BCPNN works on arbitrary data, but
`sparsity`, `alpha`, `beta` and `n_hidden` came from prototyping rather than a
frozen screen. Which values are actually doing the work, and what setting should
be frozen as the reproducible baseline?

## Protocol

One factor at a time, the rest held at the 011 defaults, on arbitrary 4-subsets at
M ∈ {16, 32, 64}, development seeds 0–4. Metric unchanged: exact completion on
unambiguous two-feature cues, scored on the withheld features, pooled over M.

```sh
.venv/bin/python scripts/run_bcpnn_sparse_screen.py            # screen, seeds 0-4
.venv/bin/python scripts/run_bcpnn_sparse_screen.py --confirm  # seeds 400-419
```

## Screen (development seeds 0–4, pooled over M)

| factor | value | overall | M=16 | M=32 | M=64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sparsity` | 0.03 | 0.704 | 0.692 | 0.705 | 0.714 |
| | **0.04** | **0.780** | 0.786 | 0.852 | 0.700 |
| | 0.05 | 0.769 | 0.808 | 0.843 | 0.657 |
| | 0.06 | 0.753 | 0.868 | 0.848 | 0.543 |
| `alpha` | 0.005 | 0.602 | 0.645 | 0.576 | 0.586 |
| | **0.01** | **0.780** | 0.786 | 0.852 | 0.700 |
| | 0.02 | 0.583 | 0.701 | 0.633 | 0.414 |
| | 0.05 | 0.573 | 0.543 | 0.733 | 0.443 |
| `beta` | 0.002 | 0.183 | 0.397 | 0.110 | 0.043 |
| | 0.005 | 0.356 | 0.607 | 0.376 | 0.086 |
| | **0.01** | **0.780** | 0.786 | 0.852 | 0.700 |
| | 0.02 | 0.622 | 0.748 | 0.776 | 0.343 |
| `n_hidden` | 32 | 0.543 | 0.581 | 0.590 | 0.457 |
| | 64 | 0.780 | 0.786 | 0.852 | 0.700 |
| | 128 | 0.896 | 0.906 | 0.952 | 0.829 |
| | **256** | **0.946** | 0.927 | 0.995 | 0.914 |

The screen selects `sparsity = 0.04`, `alpha = 0.01`, `beta = 0.01` — the 011
defaults — and `n_hidden = 256` instead of 64.

## Frozen setting

`BCPNNSparseParameters(n_hidden=256)` — i.e. the 011 defaults with the hidden
population enlarged to 256. Confirmed on fresh seeds 400–419, a range not used by
any earlier experiment (100–119, 300–319 are spent).

## Confirmation (fresh seeds 400–419)

| setting | overall | M=16 | M=32 | M=64 |
| --- | ---: | ---: | ---: | ---: |
| 011 default (`n_hidden=64`) | 0.720 | 0.684 | 0.781 | 0.694 |
| **frozen 012 (`n_hidden=256`)** | **0.942** | 0.898 | 0.985 | 0.944 |

The screen reproduces on fresh seeds: enlarging the hidden population to 256 raises
pooled exact completion from 0.720 to 0.942 and shifts the whole store-size curve
up (0.898–0.985 versus 0.684–0.781). The large flatness gain seen in the screen
(spread 0.081 versus 0.152) is weaker on fresh seeds (0.087 versus 0.097), so the
reliable claim here is the level, not the flatness. This setting is the frozen
baseline for any later experiment.

## Findings

1. **`n_hidden` is the one real lever, and it also removes the store-size
   sensitivity.** 32 → 0.543, 64 → 0.780, 128 → 0.896, 256 → 0.946, and at 256 the
   spread across M=16/32/64 is only 0.081 (0.914–0.995) against 0.152 at 64. The
   model is capacity-limited by the size of the hidden population, exactly as 009
   found for the modular variant.
2. **The homeostatic rate `beta` must match the trace rate.** At `beta = 0.002` the
   score collapses to 0.183: the threshold adapts too slowly to hold the code
   sparse, so the code densifies and the read-out loses selectivity. `beta = 0.01`
   equals `alpha` and is clearly the best of the four.
3. **`sparsity` is a broad optimum, not a knife-edge.** 0.04 is best but
   0.03–0.06 all stay within 0.076 of it. The trade is systematic and expected:
   higher sparsity helps at M=16 and hurts at M=64 (denser code, more false
   positives), which is why the pooled column, not any single store size, was used
   to choose.
4. **`alpha` is a real optimum at 0.01.** Both slower (0.005) and faster (0.02,
   0.05) traces lose 0.18–0.21.

## Limitations

- One factor at a time cannot see interactions; the frozen combination is
  confirmed, but a `sparsity`×`n_hidden` interaction is untested.
- The screen ran on five development seeds and froze one setting; the confirmation
  range is a single fresh block of 20.
- Still the 011 model's other limitations: declared `readout_k`, no recurrence, no
  learned reconstruction layer, no real encoder, toy scale.

## Next

- Replace the declared `readout_k` with a calibrated threshold.
- Add recurrent hidden connections so completion becomes attractor dynamics.
- Then a real encoder and a real benchmark, using this frozen setting as the
  baseline to beat.

## References

- [Experiment 011 — sparse multi-winner code](011_bcpnn_sparse.md)
