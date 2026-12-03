# First-spike triggered timer

This validation probe replaces centralized top-16 ranking with a deadline
triggered by the first feature spike. The fixed timer adds a constant to the
first-spike time. The relative timer adds a fraction of that time, to test
whether input timing can set the duration across datasets. Each feature
retained before the deadline contributes its own time-to-deadline value.
The simulator computes all crossing times in advance and uses a minimum to
evaluate the equivalent first-event trigger. It uses interpolated times,
a shared deadline, dense projections, and L2 normalization. Counts below
are retained features, rather than measurements of physical spikes or energy.

All arms share the same experiment-032 rate-0.02 encoder and input spike
draws. Each arm refits the same supervised delta-rule readout on the
54,000 training examples and evaluates on 6,000 validation examples.
Both datasets have the same seed-0 screen settings.

| Deadline | MNIST accuracy / mean retained | Fashion-MNIST accuracy / mean retained |
| --- | ---: | ---: |
| Rank baseline | 95.72% / 16.00 | 82.90% / 16.00 |
| Fixed +0.02 steps | 94.28% / 2.25 | 81.87% / 19.21 |
| Fixed +0.04 steps | 95.03% / 4.36 | 80.90% / 51.22 |
| Fixed +0.08 steps | 95.42% / 11.75 | 79.28% / 122.01 |
| Fixed +0.16 steps | 95.32% / 41.38 | 76.80% / 235.35 |
| Relative +2% | 93.83% / 1.52 | 81.40% / 3.56 |
| Relative +4% | 94.40% / 2.22 | 82.17% / 9.06 |
| Relative +8% | 95.02% / 4.22 | 82.35% / 26.09 |

Fixed-width timing keeps many more Fashion features than MNIST features.
The 4% relative setting is a shared sparse validation setting, with an
accuracy loss of 1.32 points on MNIST and 0.73 points on Fashion compared
with the ranking baseline. The 95th-percentile retained counts are 5
and 25, respectively.

The 4% setting was held fixed for two additional validation seeds.

| Dataset | Timer accuracy, seeds 0–2 | Rank accuracy, seeds 0–2 | Timer mean retained, seeds 0–2 |
| --- | --- | --- | --- |
| MNIST | 94.40%, 94.70%, 94.28% | 95.72%, 95.78%, 95.43% | 2.22, 2.20, 2.20 |
| Fashion-MNIST | 82.17%, 82.10%, 82.20% | 82.90%, 82.48%, 82.53% | 9.06, 8.86, 8.97 |

Across seeds the timer trades 1.18 points for 86% fewer retained MNIST
features and 0.48 points for 44% fewer retained Fashion features. The
same setting applies to both datasets. These results use the established
validation splits.

Reproduce the two screens with the following commands. For Fashion,
pass `--data data/fashion-mnist`. Per-cell outputs are under
`results/first_spike_window_*.json`.

```sh
.venv/bin/python scripts/probe_first_spike_window.py --output /private/tmp/first-spike-window-fixed.json
.venv/bin/python scripts/probe_first_spike_window.py --relative --widths 0.02 0.04 0.08 --output /private/tmp/first-spike-window-relative.json
```
