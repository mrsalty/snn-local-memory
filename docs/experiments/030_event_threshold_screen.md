# Event encoder threshold screen (exploratory)

This follow-up to [the event readout audit](030_event_readout_audit.md) tests
whether increasing feature thresholds prevents the experiment-026 encoder from
collapsing. It uses only the fixed MNIST training and validation splits, one
seed, and 512 features. It is an exploratory diagnostic, not a held-out result.

The encoder trains for three epochs on 54,000 examples, with 16 time steps,
shared inhibition 2, and thresholds 8, 12, 16, and 24. A frozen control uses
the same sampled initial feature weights. A supervised readout is trained for
20 epochs on the training features and evaluated on 6,000 class-balanced
validation examples. For the finite comparison, every feature-rate vector is
L2-normalized before the readout; this population operation is not itself a
local spiking circuit. The results are:

| Threshold | Learned accuracy | Frozen accuracy | Learned active fraction | Frozen active fraction |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 10.00% | 89.20% | 100.0% | 83.89% |
| 12 | 10.00% | 88.87% | 100.0% | 79.52% |
| 16 | 10.00% | 88.57% | 100.0% | 75.44% |
| 24 | 10.00% | 87.62% | 100.0% | 65.85% |

Active fraction counts features emitting at least one spike in the window,
not the proportion of active feature-time steps. The mean learned spike rates
are 0.572, 0.400, 0.304, and 0.201 respectively. All normalized readouts and
validation logits were finite. Every raw-rate readout and its logits were
non-finite; the 10% argmax values in those raw JSON rows are meaningless and
must not be treated as accuracy. Finite normalized readouts retain the chance
result for the learned encoders, so numeric instability is not the sole problem
in these tested cells. The frozen control demonstrates that initialization can
retain useful class information, but does not establish a competitive trained
SNN or an energy advantage.

The runner is [diagnose_event_readout.py](../../scripts/diagnose_event_readout.py).
For example:

```sh
.venv/bin/python scripts/diagnose_event_readout.py --steps 16 --threshold 24 --inhibition 2 --output /private/tmp/snn-event-audit-resumed-24.json
```

Raw per-cell outputs are retained for [8](results/030_event_threshold_8.json),
[12](results/030_event_threshold_12.json), [16](results/030_event_threshold_16.json),
and [24](results/030_event_threshold_24.json). The first three were recovered
from the interrupted run; the last was rerun after interruption. Configurations
were exploratory, and selection, seed variability, Fashion-MNIST transfer,
hardware costs, and test-set performance remain unexamined.
