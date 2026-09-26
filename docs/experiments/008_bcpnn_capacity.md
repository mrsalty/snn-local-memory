# Experiment 008 — spiking BCPNN capacity

Status: **protocol frozen; development-seed pilot complete; confirmation on fresh
seeds 300–319 recorded below**.

## Question

How does the exact-completion capacity of the standalone spiking BCPNN
([007](007_bcpnn_spiking.md)) scale with the number of stored patterns, and does
sharpening the negative coupling raise it?

[007](007_bcpnn_spiking.md) is perfect on the eight grid patterns, but those
patterns are degenerate: no ambiguous cues and maximally separated weights
(`+ln 2` versus `≈ −11`). Exploratory probing showed exact completion falling
steeply on random patterns, with the failure being a wrong per-module winner
rather than silence or global activation. This experiment turns that exploration
into a frozen protocol and pilots two rule-level levers.

## Frozen protocol

Declared before running and not adjusted afterwards.

- **Pattern family.** Random patterns with exactly one active feature per module
  (the architecture's natural family), from a seeded local generator.
- **Cue set.** All six two-feature cues per stored pattern.
- **Primary metric.** Exact completion on **unambiguous** cues: two-feature cues
  whose pair occurs in exactly one stored pattern. On an ambiguous cue the
  "correct" pattern is ill-defined, so including it would conflate task ambiguity
  with memory failure. Reported with the unambiguous-cue count, free-feature
  recovery (fraction of the two non-cue pattern features that read out active)
  and mean extra features per cue.
- **Store sizes.** M ∈ {4, 8, 16, 32, 64, 128}.
- **Seeds.** Development seeds 0–4 for the screen; the frozen setting is then
  confirmed on fresh seeds 300–319. Seeds 100–119 are spent by experiments
  001–003.
- **Levers.**
  - `baseline` — the 007 rule.
  - `negative_gain_k` — multiply every negative effective weight by k. A uniform
    shift would cancel inside the soft winner-take-all, so the lever must scale
    rather than offset.
  - `rare_pair_beta_k` — treat a pair as non-associated unless it co-occurs in at
    least k of the M stored patterns (floor `k/M`, scale-free).

```sh
.venv/bin/python scripts/run_bcpnn_capacity.py            # pilot, seeds 0-4
.venv/bin/python scripts/run_bcpnn_capacity.py --confirm  # seeds 300-319
```

## Pilot (development seeds 0–4)

Unambiguous-cue exact completion:

| M | baseline | negative_gain 2 | negative_gain 4 | rare_pair β=1 | rare_pair β=2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.973 | 0.973 | 0.973 | 0.590 | 0.000 |
| 8 | 0.764 | 0.825 | 0.818 | 0.455 | 0.010 |
| 16 | 0.472 | 0.462 | **0.556** | 0.342 | 0.058 |
| 32 | 0.144 | 0.205 | **0.252** | 0.161 | 0.007 |
| 64 | 0.073 | 0.146 | **0.196** | 0.033 | 0.000 |
| 128 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

At M = 128 almost no cue pair is unambiguous (0.2 cues on average), so the primary
metric has essentially no support and that row is uninformative — the task itself
becomes ill-posed at that store size.

Findings:

1. **Sharpening the negative side works.** `negative_gain = 4` raises exact
   completion from 0.144 to 0.252 at 32 patterns and from 0.073 to 0.196 at 64
   (about 2.7×), while also reducing extra features. This confirms the 007
   diagnosis: suppression, not positive recruitment, is the binding constraint.
2. **Flooring rare pairs backfires.** `rare_pair_beta_*` is worse than baseline
   everywhere and catastrophic at β = 2. In this regime a *legitimate* association
   typically co-occurs only once, so a floor that discards rare pairs discards the
   memory itself. Sharpening must scale the negative side, not threshold the joint.
3. **Capacity stays low in absolute terms.** Even the best lever leaves exact
   completion at 0.20–0.56 for 16–64 patterns: the rule-level lever helps but does
   not remove the limit.

## Frozen setting and confirmation

Frozen before the fresh run: `negative_gain = 4.0`, the best setting at M ≥ 16
(M = 8 is a wash between gains 2 and 4). Confirmed on seeds 300–319 against the
baseline under the same protocol.

| M | baseline exact | negative_gain 4 exact | delta |
| ---: | ---: | ---: | ---: |
| 4 | 0.925 | 0.935 | +0.010 |
| 8 | 0.728 | 0.744 | +0.016 |
| 16 | 0.418 | 0.532 | +0.114 |
| 32 | 0.192 | 0.294 | +0.102 |
| 64 | 0.059 | 0.171 | +0.112 |
| 128 | 0.000 | 0.000 | 0.000 |

The pilot's direction reproduces on fresh seeds: sharpening the negative coupling
never hurts, and the gain grows with store size — negligible at 4–8 patterns
(+0.01 to +0.02) but ≈ +0.10 to +0.11 for 16–64 patterns, matching the pilot's
≈ +0.08 to +0.12 at those sizes.

## Interpretation

The negative coupling is the binding constraint on this architecture's capacity,
and a single rule-level lever — scaling the negative side — improves it without
touching the positive recruitment. But it does not remove the limit: exact
completion remains below 0.53 for 16 or more stored patterns. The remaining
bottleneck is that the model has exactly one unit per feature per module, so
patterns sharing a feature must share a unit and cannot be separated. Removing
that bottleneck needs the modular *hidden* population of the published system
(many units per module with a sparse code), which is a representation-learning
change and belongs in a separate experiment; this project defers representation
learning by design. That change is implemented and measured in
[experiment 009](009_bcpnn_hidden.md), where it raises exact completion from 0.068
to 0.980 at 64 stored patterns on fresh seeds.

## References

- Ravichandran, N., Lansner, A. & Herman, P. (2024). [Spiking representation
  learning for associative memories](https://doi.org/10.3389/fnins.2024.1439414).
  *Frontiers in Neuroscience*, 18, 1439414.
- Lansner, A., Knoblauch, A., Ravichandran, N. B. & Herman, P. (2026 preprint).
  [Benchmarking local Hebbian learning rules for memory storage and prototype
  extraction](https://borowiecki.dev/pdf/2605.01074).
