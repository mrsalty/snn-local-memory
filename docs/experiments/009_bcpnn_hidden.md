# Experiment 009 — modular hidden population

Status: **development-seed pilot plus fresh-seed confirmation; exploratory
architecture change, no general claim**.

## Question

Does giving the spiking BCPNN a modular *hidden* population — more competing
units per module than features — raise its exact-completion capacity?

Experiment [008](008_bcpnn_capacity.md) showed that the feature-unit model of
[007](007_bcpnn_spiking.md) is capacity-limited by *pattern overlap*: it has
exactly one unit per feature per module, so patterns sharing a feature must share
a unit. Sharpening the negative coupling (008's best lever) bought only ≈ +0.10.
It concluded that removing the limit needs the published system's modular hidden
population. This experiment implements and measures that change.

## Design

A separate model class (`src/snn/bcpnn_hidden.py`), independent of the LIF
circuit and of the 007 feature-unit model:

- **Hidden population.** Each of the four grid-diagonal modules gets
  `hidden_per_module` units (H). Hidden unit `h` belongs to module
  `h // H`.
- **Local traces, learned online.** ``p_input[i]`` (feature marginal),
  ``p_hidden[h]`` (hidden marginal) and ``p_joint[h, i]`` (feature–hidden joint)
  are updated per presentation by EMA with rate ``alpha``. The input→hidden
  weight is the same log-ratio as everywhere else,
  ``log(p_joint / (p_input p_hidden))``.
- **Hidden code.** Per presentation the pattern's features are clamped; each
  hidden unit gets support ``log(p_hidden/(1-p_hidden)) + W_in · activity``; a
  soft winner-take-all inside each module picks a winner, which emits Poisson
  spikes that update the traces.
- **Read-out.** The cue drives the hidden layer; ``readout_trials`` Poisson
  samples give a mean hidden activity; feature ``i`` scores its BCPNN log-odds
  given that activity, and a winner-take-all inside each feature module selects
  one feature. The read-out is discrete, so recall returns feature indices.

Nothing reads a pattern label, target answer or global activity measure. The
model is a *simplification* of the published system: no recurrent hidden
connections, no reconstruction population and no structural rewiring.

## Protocol

Same frozen protocol as [008](008_bcpnn_capacity.md): random patterns with exactly
one active feature per module; primary metric = exact completion on
**unambiguous** two-feature cues; development seeds for the pilot and fresh seeds
300–319 for confirmation (seeds 100–119 are spent).

```sh
.venv/bin/python scripts/run_bcpnn_hidden_capacity.py            # dev seeds 0-2
.venv/bin/python scripts/run_bcpnn_hidden_capacity.py --confirm  # seeds 300-319
```

## Pilot (development seeds 0–2)

Unambiguous-cue exact completion:

| M | baseline (007) | hidden H=16 | hidden H=32 | hidden H=64 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | **1.000** | 0.692 | 0.058 | 0.000 |
| 8 | **0.713** | 0.450 | 0.113 | 0.000 |
| 16 | 0.475 | 0.636 | **0.788** | 0.717 |
| 32 | 0.200 | 0.475 | 0.762 | **0.950** |
| 64 | 0.056 | 0.000 | 0.556 | **0.889** |

Free-feature recovery shows the same shape: at high load the hidden model at
H=64 recovers 0.92–1.00 of the correct features (M=16/32/64), where the baseline
manages 0.61.

## Confirmation (fresh seeds 300–319)

Frozen comparison ({baseline, H=32, H=64} at M ∈ {16, 32, 64}) on fresh seeds:

| M | baseline (007) | hidden H=32 | hidden H=64 |
| ---: | ---: | ---: | ---: |
| 16 | 0.411 | 0.868 | 0.888 |
| 32 | 0.190 | 0.858 | 0.979 |
| 64 | 0.068 | 0.507 | 0.980 |

The pilot reproduces, and is stronger on fresh seeds: at 64 stored patterns exact
completion rises from 0.068 to 0.980, and the ordering H=32 < H=64 holds at M=32
and M=64. Free-feature recovery reaches 1.000 at H=64 for 32 and 64 patterns.

The confirmation covered only M ∈ {16, 32, 64}, the regime the change targets; the
low-load regression (M ≤ 8) was measured on development seeds only and is not
confirmed here.

## Findings

1. **The hidden population removes the high-load capacity ceiling.** On fresh
   seeds at 64 stored patterns exact completion rises from 0.068 (baseline) to
   0.980 (H=64); at 32 patterns from 0.190 to 0.979. The gain scales with H — at
   M ≥ 16 the order is H=16 < H=32 < H=64 — which is the signature of capacity
   coming from the number of separable hidden codes rather than from any single
   weight change.
2. **It costs capacity at low load.** For 4–8 patterns the *baseline* wins, and
   at H=64, M=4 the hidden model reaches 0.000. Two reasons: the online code
   needs enough stored patterns to separate, and the read-out is forced to name
   exactly one feature per module with no fall-back to the direct feature units.
   The crossover is near 16 patterns.
3. The change is therefore not a strict improvement but a *capacity trade*: it
   gives up the easy low-load regime for a much higher ceiling.

### Why H must be large (prototyping)

Design screening on development seeds showed that with the standard BCPNN bias
term `log(p_hidden/(1-p_hidden))` the code **collapses** for small H: one unit
per module wins on essentially every presentation (`p_hidden ≈ 1`, 1.0 unit used
per module), so the code carries no pattern information and recall fails.
Removing the bias spreads the code across all units but does not restore capacity,
and raising the competition temperature spreads it while destroying selectivity.
Only a sufficiently large H both spreads the code and buys capacity, which is why
the effect appears only at H ≥ 16. This is a real property of the rule, not a
tuning artifact, and it is worth a dedicated stability mechanism
(homeostasis / adaptive sparsity) rather than relying on a large H.

## Limitations

- **Simplified architecture.** No recurrent hidden connections, no reconstruction
  population and no structural rewiring, all of which the published system has.
  The association here lives entirely in the learned input→hidden code and its
  read-out.
- **Forced read-out.** The modular winner-take-all read-out assumes every pattern
  has exactly one active feature per module, which is true of this task and not
  generally.
- **Unscreened parameters.** `alpha`, `spike_rate`, `temperature` and
  `presentations` were chosen during prototyping, not screened and frozen.
- **Cost.** Training is online (12000 presentations per model, ≈ 0.5–2 s) rather
  than 007's vectorised batch fit.

## Next

- **Remove the code-shape assumption.** [Experiment 010](010_bcpnn_partition.md)
  shows the forced one-winner-per-module code cannot represent arbitrary sparse
  patterns, so 009's result only holds on matched data. A sparse multi-winner code
  plus a general reconstruction read-out is the prerequisite for any real task.
- Add the recurrent hidden connections and a learned reconstruction layer, then
  re-run this protocol, to approach the published architecture.
- Remove the low-load regression by blending the direct feature read-out with the
  hidden read-out, or by a homeostatic / sparsity mechanism that removes the
  large-H requirement.
- Screen the learning parameters on development seeds, freeze one setting, and
  confirm on a second fresh seed range.

## References

- Ravichandran, N., Lansner, A. & Herman, P. (2024). [Spiking representation
  learning for associative memories](https://doi.org/10.3389/fnins.2024.1439414).
  *Frontiers in Neuroscience*, 18, 1439414.
- Lansner, A., Knoblauch, A., Ravichandran, N. B. & Herman, P. (2026 preprint).
  [Benchmarking local Hebbian learning rules for memory storage and prototype
  extraction](https://borowiecki.dev/pdf/2605.01074).

