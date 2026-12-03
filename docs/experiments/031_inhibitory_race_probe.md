# Delayed shared-inhibition inference probe

This exploratory MNIST validation pilot asks whether the experiment-031
first-spike timing code can be replaced at inference by a shared inhibitory
feedback mechanism. It retains experiment 031's **centralized first-winner
training**, its learned and frozen weight banks, data split, readout learning,
and random seed. It therefore is not an end-to-end inhibitory SNN.

Each of eight input-spike steps is divided into eight integration substeps.
Each feature spikes at most once after crossing threshold 4. Each feature spike
subtracts `gain` from all feature voltages at the **next** substep, so
simultaneous crossings are not prevented. This models a shared population
feedback signal as an aggregate count, not a separately simulated inhibitory
neuron. At the end of the window, the exponentially decayed trace of each
feature spike is L2-normalized per example and fed to the original supervised
delta readout. Implementation uses dense products and population normalization.

The comparison uses identical weights and independent but matched training and
validation spike random seeds. The ranking arm is experiment 031's centralized
top-16 latency-margin code, with fractional crossing interpolation. The arms
change inhibition, time quantization and readout coding simultaneously; their
performance gap is not a causal isolation of any one component.

| Inference | Learned accuracy | Frozen accuracy | Mean active learned/frozen |
| --- | ---: | ---: | ---: |
| Inhibition gain 0.1 | 84.82% | 87.28% | 280.86 / 253.89 |
| Inhibition gain 2.0 | 85.93% | 86.32% | 25.32 / 23.24 |
| Centralized top-16 latency code | 95.92% | 93.97% | 16 / 16 |

The stronger gain produces sparse activity but does not preserve the trained
bank's benefit in this implementation. All validation examples emitted at least
one feature spike. These are exploratory seed-0 results on the 54,000-example
training / 6,000-example validation split. Fashion-MNIST, further seeds, and
the test set were not evaluated. Event fanout, wall-clock latency and energy
were not measured; no hardware efficiency can be inferred from sparsity.

Reproduce the two conditions with:

```sh
.venv/bin/python scripts/probe_inhibitory_race.py --gain 0.1 --output /private/tmp/inhibitory-race-mnist.json
.venv/bin/python scripts/probe_inhibitory_race.py --gain 2.0 --output /private/tmp/inhibitory-race-mnist-2.json
```

Saved raw outputs: [gain 0.1](results/inhibitory_race_mnist_gain_0_1.json) and
[gain 2.0](results/inhibitory_race_mnist_gain_2.json). A useful next test would
isolate latency encoding from competition, and separately simulate an inhibitory
population with finite delays and calibrated time resolution.
