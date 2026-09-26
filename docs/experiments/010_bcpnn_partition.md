# Experiment 010 — is the hidden population task-shaped?

Status: **development-seed probe; localises the blocker, does not demonstrate a
usable model**.

## Question

The [009](009_bcpnn_hidden.md) result was measured on data generated from the
model's own hardcoded module partition, and its read-out is forced to name exactly
one feature per module. Was the capacity gain therefore an artifact of the
partition, or of the "one active feature per module" assumption?

This is the gate before any work to scale the model to a real task: if the win
depends on a structure the task supplied, scaling it would only make a
task-shaped result bigger.

## Design

`fit` now accepts a `modules` partition (see `src/snn/bcpnn_hidden.py`), so the
competition structure can be a fixed cover that the data has not leaked into. Two
partitions are compared:

- **diagonal** — the default grid-diagonal partition used by 009.
- **random** — a fixed random cover of the 16 features into four modules of four.

Each is run against two data families:

- **one-per-module** — exactly one active feature per module *of that partition*,
  i.e. data matched to the model's assumption.
- **arbitrary** — arbitrary 4-subsets of the 16 features, i.e. data no partition
  was chosen for.

Primary metric is the same frozen one: exact completion on unambiguous two-feature
cues. Also reported is the **representable fraction**: the share of patterns with
at most one active feature per module, which is the share the forced code can
represent at all.

```sh
.venv/bin/python scripts/run_bcpnn_hidden_partition.py
```

## Results (development seeds 0–2)

| partition | data | M | representable | exact |
| --- | --- | ---: | ---: | ---: |
| diagonal | one-per-module | 16 | 1.00 | 0.731 |
| diagonal | one-per-module | 32 | 1.00 | 0.760 |
| random | one-per-module | 16 | 1.00 | 0.670 |
| random | one-per-module | 32 | 1.00 | 0.804 |
| diagonal | arbitrary | 16 | 0.17 | 0.090 |
| diagonal | arbitrary | 32 | 0.16 | 0.112 |
| random | arbitrary | 16 | 0.10 | 0.098 |
| random | arbitrary | 32 | 0.10 | 0.123 |

## Findings

1. **The diagonal partition is not special.** With matched data the random
   partition performs the same as the diagonal one (0.670/0.804 versus
   0.731/0.760). The competition structure does not have to be the one derived
   from the task, so this particular task-shaping worry is removed.
2. **The blocker is the "one active feature per module" code shape.** On arbitrary
   data exact completion collapses to 0.09–0.12 for *both* partitions, and only
   10–17% of patterns are even representable, because the soft winner-take-all
   admits a single winner per module. The other 83–90% of patterns cannot be
   encoded at all, so no amount of training can recover them.
3. So 009's headline is a **matched-assumption** result: it is only meaningful on
   data whose within-module exclusion structure is known in advance. That is not
   what a real task supplies.

## Implication for scaling

The change needed before any real-task work is **not** the partition; it is to
replace the one-winner-per-module code with a *sparse* code that may activate more
than one unit per module, plus a general (reconstruction-style) read-out instead
of a forced one-per-module selection. Until then the model is structurally unable
to represent arbitrary sparse patterns, which is the regime a real task lives in.

That change is implemented and measured in
[experiment 011](011_bcpnn_sparse.md), where exact completion on the same arbitrary
data rises from 0.09–0.12 to **0.77–0.81** on fresh seeds.

## References

- [Experiment 009 — modular hidden population](009_bcpnn_hidden.md)
- Ravichandran, N., Lansner, A. & Herman, P. (2024). [Spiking representation
  learning for associative memories](https://doi.org/10.3389/fnins.2024.1439414).
  *Frontiers in Neuroscience*, 18, 1439414.
