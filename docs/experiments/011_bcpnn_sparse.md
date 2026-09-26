# Experiment 011 — sparse multi-winner code with a general read-out

Status: **development pilot plus fresh-seed confirmation; the first BCPNN variant
that works on data it was not shaped for.**

## Question

Can the BCPNN model represent and recall **arbitrary** sparse patterns, instead of
only the one-feature-per-module family its competition structure assumed?

[Experiment 010](010_bcpnn_partition.md) localised the blocker precisely: the soft
winner-take-all admits one winner per module, so any pattern with two active
features in the same module is unrepresentable — only 10–17% of arbitrary patterns
were representable and exact completion fell to 0.09–0.12. It concluded that the
prerequisite for any real-task work is a sparse multi-winner code plus a general
read-out. This experiment implements that and measures it.

## Design

A separate model class (`src/snn/bcpnn_sparse.py`), independent of the LIF circuit:

- **Sparse multi-winner hidden code.** ``n_hidden`` independent units. Instead of a
  per-module softmax, each unit fires from its own sigmoid activation
  ``sigmoid((support - theta_h) / temperature)``, so **any number of units may be
  active**. Sparsity comes from a per-unit homeostatic threshold ``theta_h``,
  nudged each presentation by ``beta * (spike - sparsity)``: a unit that fires above
  the target has its activation lowered. Every update is local to one unit or one
  synapse.
- **General read-out.** Feature ``i`` scores its BCPNN log-odds given the hidden
  activity; the read-out keeps the given cue and fills in the ``readout_k - |cue|``
  highest-scoring remaining features, so it emits a full variable-set completion
  rather than one feature per module.

Ablation that isolates the cause (development seeds): the same code with a plain
threshold read-out (no rank selection) reaches 0.39–0.74, so most of the gain is
the *code*, and the read-out fixes the residual under-activation.

## Protocol

As in [008](008_bcpnn_capacity.md) but with **arbitrary** data: random 4-subsets of
the 16 features, so nothing is matched to the model. Metric is exact completion on
unambiguous two-feature cues, scored on the withheld features. Development seeds
0–2 for the pilot; fresh seeds 300–319 for confirmation.

```sh
.venv/bin/python scripts/run_bcpnn_sparse_capacity.py            # dev seeds 0-2
.venv/bin/python scripts/run_bcpnn_sparse_capacity.py --confirm  # seeds 300-319
```

## Pilot (development seeds 0–2)

Exact completion on arbitrary data:

| model | M=16 | M=32 | M=64 |
| --- | ---: | ---: | ---: |
| baseline 007 (feature unit) | 0.015 | 0.000 | 0.000 |
| modular hidden (forced one winner) | 0.089 | 0.115 | 0.047 |
| **sparse multi-winner (011)** | **0.815** | **0.877** | **0.674** |

## Confirmation (fresh seeds 300–319)

| model | M=16 | M=32 | M=64 |
| --- | ---: | ---: | ---: |
| baseline 007 (feature unit) | 0.031 | 0.004 | 0.000 |
| modular hidden (forced one winner) | 0.116 | 0.100 | 0.012 |
| **sparse multi-winner (011)** | **0.778** | **0.810** | **0.767** |

The pilot reproduces on fresh seeds. The sparse code is also *more stable across
store size* (0.767–0.810) than either earlier model, and its free-feature recovery
holds at 0.82–0.86 where the forced one-winner model falls to 0.38.

## Findings

1. **The task-shaping blocker is removed.** On arbitrary data the sparse code
   reaches 0.67–0.88 exact completion where the forced one-winner model managed
   0.05–0.12 and the feature-unit baseline was at chance (0.000–0.015). This is the
   first BCPNN variant in the project that is not measured on data matched to its
   own structure.
2. **It also beats the matched-data results.** The feature-unit baseline reached
   0.475/0.200/0.056 at 16/32/64 patterns *on data matched to it*; the sparse code
   exceeds that on data matched to nothing.
3. **Sparsity control is the sensitive knob, not the partition.** Design screening
   showed the target sparsity must sit near 0.04–0.05 of the hidden population:
   at 0.08 the code is too dense and M=64 collapses to 0.21; too low and the code
   under-activates.

## Limitations

- **Declared read-out sparsity.** ``readout_k`` (the pattern sparsity) is supplied;
  the network still has to choose *which* features. A pure threshold read-out gives
  lower but non-zero results (0.39–0.74), so this is a real but not decisive
  assumption.
- **Unscreened parameters.** ``sparsity``, ``alpha``, ``beta``, ``n_hidden`` and
  ``presentations`` came from prototyping, not a frozen screen.
- **Still not the published architecture.** No recurrent hidden connections, no
  learned reconstruction layer, no structural rewiring, and no real encoder.
- **Toy scale and one task family.** 16 features, 4-of-16 patterns only.

## Next

- Replace the declared ``readout_k`` with a calibrated threshold so the pattern
  sparsity is not supplied.
- Add the recurrent hidden connections so completion becomes attractor dynamics.
- Screen ``sparsity`` / ``alpha`` / ``beta`` / ``n_hidden`` on development seeds,
  freeze one setting, confirm on a second fresh range.
- Only then introduce a real encoder and a real benchmark.

## References

- [Experiment 010 — task-shaping check](010_bcpnn_partition.md)
- Ravichandran, N., Lansner, A. & Herman, P. (2024). [Spiking representation
  learning for associative memories](https://doi.org/10.3389/fnins.2024.1439414).
  *Frontiers in Neuroscience*, 18, 1439414.
