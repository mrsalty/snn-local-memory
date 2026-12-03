# First-spike decoding with count-triggered inhibition

A shared counter receives one arrival from each feature neuron that crosses
threshold. Once the count reaches 17, the circuit sends a stop signal at the
end of that simulation substep. Several neurons can spike in that substep, so
the resulting spike count can exceed 17. Each feature accumulates a local
ramp from its first threshold crossing until the stop signal. If the count
never reaches 17, the ramp is read at the end of the eight-step input window.
The simulation evaluates the ramps as stop time minus interpolated crossing
time, rectified at zero.

Both arms use identically trained experiment-032 feature weights (rate 0.02),
identical Bernoulli input draws and the exact supervised readout weights
trained on the centralized rank features. The circuit uses no sort or top-k.
Its readout relies on a linear classifier without a bias, so multiplying all
features in one example by a positive normalization factor would leave the
predicted class unchanged. The score magnitudes need not agree across arms.
Training the feature weights and reference readout still uses the original
centralized procedure.

The seed-0 development screen compares subdivision counts of 8, 32 and 128.
Each original input step holds its input current constant through the
substeps. Finer timing reduces the extra crossings between the threshold
arrival and the stop broadcast. The same 128-substep setting was selected for
both datasets before the additional validation runs.

| Seed-0 validation | Centralized rank | 8 substeps | 32 substeps | 128 substeps |
| --- | ---: | ---: | ---: | ---: |
| MNIST accuracy | 95.72% | 94.07% | 95.62% | 95.73% |
| Fashion-MNIST accuracy | 82.90% | 70.12% | 78.68% | 82.32% |
| MNIST feature spikes/image | — | 44.18 | 21.84 | 18.11 |
| Fashion-MNIST feature spikes/image | — | 126.53 | 43.60 | 22.78 |

| Three-seed validation, fixed 128 | Centralized rank | Count stop | Mean feature spikes/image |
| --- | ---: | ---: | ---: |
| MNIST | 95.72%, 95.78%, 95.43% | 95.73%, 95.77%, 95.38% | 18.11 |
| Fashion-MNIST | 82.90%, 82.48%, 82.53% | 82.32%, 82.12%, 82.05% | 22.77 |

With distinct, exact crossing times and an immediate stop, the 17th spike
would set precisely the same sampling time as the reference ranking.
Delayed transmission and timing coincidences explain why the finite-step
implementation can differ. The finer resolution is part of the result.
At 128 substeps the feature count still exceeded 17 for about 56% of MNIST
inputs and 83% of Fashion-MNIST inputs on validation.

The fixed 128 setting then ran on 10,000 official test images per dataset
with models fitted on 54,000 examples. Both official datasets have been used
in earlier project experiments. No settings were selected from these scores.

| Three-seed test | Centralized rank | Count stop | Paired mean change | Mean feature spikes/image |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 94.65%, 94.80%, 94.67% | 94.61%, 94.76%, 94.58% | −0.06 pp | 18.17 |
| Fashion-MNIST | 81.77%, 82.00%, 81.72% | 81.06%, 81.04%, 81.32% | −0.69 pp | 22.85 |

The mean count-stop test accuracy is 94.65% on MNIST and 81.14% on
Fashion-MNIST. Mean stop times are 0.652 and 0.453 input steps. The largest
paired loss is 0.96 points across the six test runs.

The mean stop times at 128 substeps were 0.658 and 0.455 original input steps,
respectively. The modeled input delivery ratio divides total active input
pixels in steps beginning before the stop by total active input pixels in the
original eight-step stream. It charges the entire stop step and assumes equal
fan-out and that a gate suppresses later deliveries. Ratios were 12.71% and
12.64%. This count excludes counter and stop broadcast messages, ramp
processing and classifier work. The runner still draws the full random input
stream to align the comparisons and uses dense matrix products within live
batches. The stop times describe the model and the finer resolution has a
simulation cost. Physical latency, total hardware energy and throughput need
separate measurements.

Reproduce the seed-0 comparison with:

```sh
.venv/bin/python scripts/probe_count_stop_spike_decoder.py --data data/mnist --seed 0 --output /private/tmp/count-stop-mnist.json
.venv/bin/python scripts/probe_count_stop_spike_decoder.py --data data/fashion-mnist --seed 0 --output /private/tmp/count-stop-fashion.json
```

For replication use `--subdivisions 128` and seeds 0, 1, and 2. Add
`--test` for official test evaluation with the same selected settings.
Raw results are retained in `results/count_stop_*.json`.
