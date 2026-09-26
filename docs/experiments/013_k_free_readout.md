# Experiment 013 — cardinality-free read-out

Status: **development screen plus fresh-seed confirmation; removes the last
task-shaped assumption in the model and quantifies its cost.**

## Question

The [011](011_bcpnn_sparse.md)/[012](012_bcpnn_sparse_screen.md) model still
supplies the pattern cardinality `readout_k`: the read-out keeps the cue and fills
in the `readout_k - |cue|` highest-scoring features. Can the read-out decide the
set size itself, and what does that cost?

## Design

`readout_mode` added to `BCPNNSparseParameters`:

- `"rank"` (default, unchanged) — keeps the cue and fills in `readout_k - |cue|`
  features. This *supplies* the cardinality.
- `"threshold"` — cardinality-free: returns every feature whose BCPNN log-odds is
  at or above `readout_threshold`. The network decides how many features to return.

The threshold is a single scalar hyperparameter, screenable like any other — a
scale, not a task constant.

## Protocol

Screen `readout_threshold` over {−4, −3, −2, −1, 0, +1, +2} on development seeds
0–4 with the 012 frozen model (`n_hidden=256`), pooled over M ∈ {16, 32, 64}, with
the rank read-out as the reference. Freeze one threshold and confirm on fresh seeds
500–519, a range not used by any earlier experiment.

```sh
.venv/bin/python scripts/run_bcpnn_threshold_readout.py            # screen, seeds 0-4
.venv/bin/python scripts/run_bcpnn_threshold_readout.py --confirm  # seeds 500-519
```

## Screen (development seeds 0–4)

| read-out | exact | mean free set size (true = 2) |
| --- | ---: | ---: |
| threshold −4 | 0.846 | 2.69 |
| threshold −3 | 0.854 | 2.56 |
| threshold −2 | 0.866 | 2.31 |
| **threshold −1** | 0.865 | **2.00** |
| threshold 0 | 0.800 | 1.75 |
| threshold +1 | 0.699 | 1.50 |
| threshold +2 | 0.544 | 1.20 |
| **rank `k=4` (reference)** | **0.944** | 2.00 |

Frozen: `readout_threshold = -1.0`, the value whose mean free set size matches the
true withheld-feature count exactly (2.00); −2 scores the same but over-emits.

## Confirmation (fresh seeds 500–519)

| read-out | exact | mean free set size (true = 2) |
| --- | ---: | ---: |
| **rank `k=4` (reference)** | **0.950** | 2.00 |
| **threshold −1 (frozen, cardinality-free)** | **0.868** | 2.01 |

The screen reproduces on fresh seeds: the cardinality-free read-out scores 0.868
against 0.950 — a cost of **0.082** for dropping `readout_k` — and its set size
stays calibrated (2.01 against the true 2).

## Findings

1. **The last task-shaped assumption can be dropped.** The cardinality-free
   read-out reaches **0.868** on fresh confirmation against **0.950** for the rank
   read-out (development screen 0.865 versus 0.944), so supplying `readout_k` is
   worth about **0.082** — real, but small next to the ≈0.71 gain that replacing
   the one-winner-per-module code bought in 011 (modular hidden 0.076 mean versus
   sparse 0.785 mean on arbitrary data).
2. **The read-out under-activates at recall, and that is what the threshold
   fixes.** At threshold 0 the read-out returns only 1.75 features when 2 are
   withheld; lowering the threshold to −1 repairs the sizes and buys 0.065. The
   reason is structural: at recall the cue drives less hidden activity than a full
   pattern did during training, so a threshold calibrated under training
   conditions is too high.
3. **Part of the residual gap is the metric, not the model.** The rank read-out
   always emits exactly the right number of features, so it is structurally less
   likely to fail an all-or-nothing exact-set comparison: at threshold −2 the score
   is the same (0.866) but the read-out over-emits 2.31 features, and every extra
   feature costs an exact match. A precision/recall metric would narrow the gap.

## Limitations

- The threshold is still a hyperparameter; what has been removed is the *task
  constant* `k`, not all knowledge. That is a much weaker assumption.
- The default is still `"rank"`, so experiment 011 and 012 reproduce exactly.
  Flipping the default would change their recorded numbers.
- Single fresh block of 20 seeds; one model family; unchanged toy scale.

## Next

- Report precision/recall alongside exact-set so cardinality effects are visible.
- Add recurrent hidden connections so completion becomes attractor dynamics.
- Then a real encoder and a real benchmark, with the 012 setting as the baseline.

## References

- [Experiment 011 — sparse multi-winner code](011_bcpnn_sparse.md)
- [Experiment 012 — parameter screen and freeze](012_bcpnn_sparse_screen.md)
