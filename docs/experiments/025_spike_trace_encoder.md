# Experiment 025 — spike-trace competitive encoder

## Question

Can the experiment-024 competitive feature learner update its centroids from
actual sampled input spikes and local presynaptic traces, while retaining its
classification performance across MNIST and Fashion-MNIST?

## Method

The experiment-024 data split, 1,024 competitive features, 16 surviving
competitors, and locally trained label readout are retained. Each grayscale pixel
is an independent Bernoulli spike source at each time step, with its pixel value
as probability. A presynaptic trace is updated locally as:

`trace(t) = 0.8 trace(t-1) + input_spike(t)`.

Over 8 or 16 steps, each feature's unit-norm centroid receives current from the
normalized mean trace. The strongest feature wins, and only that centroid moves
toward the trace. This is a local, winner-only update: no label, hidden error,
or derivative reaches the encoder. The downstream label readout remains the
supervised output-local delta rule from experiment 024.

The MNIST validation screen crossed widths 512/1,024, steps 8/16, and 8/16
surviving competitors. It froze the highest validation score, resolving the tie
in favour of eight steps. It then evaluated seeds 0–2 on official MNIST test
images. Fashion-MNIST uses the frozen MNIST setting without a new screen.

```sh
.venv/bin/python scripts/run_spike_encoder_classifier.py --output outputs/spike-encoder-screen.json
.venv/bin/python scripts/run_spike_encoder_classifier.py --freeze outputs/spike-encoder-screen.json --output outputs/spike-encoder-confirm.json
.venv/bin/python scripts/run_spike_encoder_classifier.py --data data/fashion-mnist --freeze outputs/spike-encoder-screen.json --output outputs/spike-encoder-fashion-confirm.json
```

## Results

The screen froze 1,024 features, eight steps, and 16 competitors at validation
accuracy **96.92%**. Results are mean ± sample standard deviation over three
training and spike-sampling seeds:

| Model | MNIST test | Fashion-MNIST test |
|---|---:|---:|
| Spike-trace competitive encoder | **96.24 ± 0.04%** | **84.03 ± 0.03%** |
| Same sampled initial centroids, no encoder updates | 94.81 ± 0.03% | 83.19 ± 0.26% |
| Experiment-024 rate encoder | 96.30 ± 0.13% | 84.71 ± 0.24% |

The spike-trace model is 0.06 percentage points below the rate baseline on
MNIST and 0.68 below it on Fashion-MNIST, meeting the predeclared two-point
bridge gate on both datasets. Local spike-trace learning improves over its
no-learning control by 1.43 points on MNIST and 0.84 points on Fashion-MNIST.

## What this establishes

The result is meaningful evidence that the first competitive feature layer can
learn from sampled presynaptic spikes while preserving nearly all of the
rate-model classification result. The local update is not a surrogate-gradient
or backprop update, and no error signal is transported into the encoder.

## Limits

This is not an end-to-end SNN. The competition is still calculated centrally by
a top-k operation on analog currents; feature neurons do not emit and learn from
their own output spike trains. The label rule uses analog feature averages and a
teacher-minus-output signal. Batch aggregation, dense matrix products, and
unit-norm renormalization remain implementation conveniences rather than a
measured E/I circuit or neuromorphic device. We do not report energy, latency,
synaptic events, Dale-law compliance, or temporal task learning.

Therefore it would be incorrect to call this a replacement for backpropagation,
or a fully spike-trained network. It is a validated intermediate bridge: local
input spikes and traces support useful competitive representation learning.

## Next milestone

Replace centralized top-k competition with a measured E/I winner circuit and
make feature-unit output spikes drive the label synapses. Preserve the same
two-dataset protocol and require accuracy within two percentage points of this
experiment, plus reported spike counts, latency, and synaptic-event count.
