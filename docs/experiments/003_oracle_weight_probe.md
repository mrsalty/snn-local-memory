# Oracle-weight probe — exploratory diagnostic

This asks whether the existing network can complete a pattern when connection
strengths are assigned using the correct patterns. It does not test learning.

## Method

Keep the experiment 002 wiring, feature populations, inhibitory weights, input,
reset, frozen recall, and scoring windows. Set each existing E→E connection to
the tested strength if its two features share any stored pattern (including
connections within one feature). Set other E→E connections to zero. Do not add
connections. This uses pattern labels deliberately, outside the learning rules.

Use development seeds 0–2, all 48 two-feature cues, and one input realization
per cue. Compare against original weights, no recurrence, and weights shuffled
within each receiving cell. Shuffling preserves each cell's total incoming
strength and weight distribution. Also check an empty cue after reset.

First screen strengths 0.5, 1, 2, 4, and 8 mV, within the original bounds. After
observing no completion at 4 and widespread activation at 8 on seed 0, explore
5, 6, and 7 mV on the same development seeds. This second screen is exploratory,
chosen after seeing results. Held-out seeds 100–119 are untouched.

```sh
.venv/bin/python scripts/run_oracle_probe.py
.venv/bin/python scripts/run_oracle_probe.py --strengths 5 6 7 --output outputs/oracle-probe-intermediate
```

Saved JSON includes configuration, strengths, per-cue scores, seed summaries,
and empty-cue checks. The primary window is 50–100 ms while the cue is present;
the secondary window is 200–300 ms after it ends. A result in the primary window
does not establish persistent activity after the cue.

## Results (three development seeds)

Means across seeds, in the primary window:

| Strong connection | Missing features recovered | Unrelated features activated | F1 | Highest 50 ms E rate |
| --- | --- | --- | --- | --- |
| 0.5, 1, 2, 4, 5 mV | 0% | 0% | 0 | ≤8 Hz |
| 6 mV | 38.2% | 0% | 0.424 | 11.6 Hz |
| 7 mV | 98.3% | 8.5% | 0.850 | **139.2 Hz** |
| 8 mV | 100% | 93.8% | 0.276 | 191.5 Hz |

Original weights and no recurrence recover nothing. Shuffled weights recover
nothing at every strength (at 8 mV their false-positive rate is 0.06%). All
empty-cue tests are silent.

At 7 mV, seeds 0 and 1 have maximum window rates of 23.6 and 23.3 Hz. Seed 2
has a 139.2 Hz window, exceeding the original 100 Hz stability gate. Therefore
the 7 mV setting is promising for completion but is not reliably stable. At
6 mV there is selective, stable but incomplete recall. These results establish
that the existing wiring supports some selective completion with deliberately
assigned weights; they do not establish a setting satisfying every criterion.

After the cue ends, recovery at 6 mV is zero. At 7 mV, both recovery and false
positives are 0.7% in the secondary window. Thus the useful completion is driven
by the cue; there is no useful sustained recall in that late window.

Verification: 118 unit tests pass, including an independent check that the
assigned weights match shared grid rows/columns and preserve all fixed weights.
The new script and test pass Ruff lint and formatting; `git diff --check` passes.

## Interpretation limits

A successful assignment shows the tested wiring can support recall. It does not
show that a local learning rule can discover those weights. Failure of these
assignments would not prove that every possible weight assignment fails.
Three seeds and one input realization per cue are an exploratory check, not a
held-out confirmation or the full experiment decision test.
