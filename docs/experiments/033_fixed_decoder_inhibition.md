# Inhibition with fixed first-spike weights and decoder

The experiment-032 encoder learned at rate 0.02 and the supervised decoder
trained on uninhibited timing features. Each validation arm reused those
weights and the same input spike draws. Only the gain of shared inhibitory
feedback changed. Each feature can fire once. The count of new spikes
produces an inhibitory voltage decrement at the following substep.
The eight input steps each contain eight simulation substeps.

All arms use interpolated crossing times, the same top-16 features relative
to the 17th crossing (or window end), and the same L2 normalization. At zero
gain the runner checks that the input to the decoder matches experiment 032's
original encoder within floating-point tolerance.

| Dataset | Gain | Validation accuracy | Feature spikes per image |
| --- | ---: | ---: | ---: |
| MNIST | 0 | 95.72% | 511.9 |
| MNIST | 0.1 | 95.15% | 280.0 |
| MNIST | 2.0 | 94.70% | 25.4 |
| Fashion-MNIST | 0 | 82.90% | 511.9 |
| Fashion-MNIST | 0.1 | 82.67% | 393.8 |
| Fashion-MNIST | 2.0 | 82.32% | 101.2 |

These are exploratory seed-0 runs on 6,000 validation examples per dataset.
Strong inhibition reduced emitted feature spikes by about 95% on MNIST and
80% on Fashion-MNIST at a cost of 1.02 and 0.58 percentage points.
At gain 2.0, 6.18% and 4.25% of examples, respectively, emitted fewer than
17 spikes. The remaining centralized rank operation still selects among
the emitted spikes. The simulation computes dense input projections and
reports feature spikes only. Total synaptic events, wall-clock latency and
energy were outside the measurement protocol.

Reproduce with:

```sh
.venv/bin/python scripts/probe_fixed_decoder_inhibition.py --output /private/tmp/fixed-decoder-mnist.json
.venv/bin/python scripts/probe_fixed_decoder_inhibition.py --data data/fashion-mnist --output /private/tmp/fixed-decoder-fashion.json
```

Raw results: [MNIST](results/fixed_decoder_inhibition_mnist_0.json) and
[Fashion-MNIST](results/fixed_decoder_inhibition_fashion_0.json).
