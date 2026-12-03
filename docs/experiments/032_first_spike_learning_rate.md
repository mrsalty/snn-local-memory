# First-spike learning rate confirmation

Experiment 031 improved MNIST with a weight update rate of 0.2 but hurt
Fashion-MNIST. A seed-0 Fashion validation screen compared update rates
0.02, 0.05, 0.1 and 0.2. Accuracy was 82.90%, 82.62%, 81.82% and 80.15%,
respectively, against 80.57% for frozen features. The 0.02 setting was fixed
before official test evaluation and beat the frozen control on all three
validation seeds for both datasets.

| Official test, seeds 0–2 | Trained per seed | Frozen per seed | Mean gain |
| --- | --- | --- | ---: |
| MNIST | 94.65%, 94.80%, 94.67% | 92.72%, 92.64%, 92.65% | +2.04 pp |
| Fashion-MNIST | 81.77%, 82.00%, 81.72% | 79.63%, 80.52%, 80.17% | +1.72 pp |

Each arm used 54,000 training examples and 10,000 official test examples.
The frozen arm used the same sampled starting weights, and both arms trained
the supervised readout. The test sets have been used in earlier project work.
This confirms the trained-versus-frozen gain under the selected protocol.
Experiment 024's backprop MLP reached 98.09% and 88.68%, using a different
architecture. This pilot still uses centralized timing arbitration, top-16
ranking and normalization. It measures classification accuracy.

The [Fashion diagnostic](fashion_race_representation_diagnostic.md) found
that the original update rate concentrated feature use. Whether the smaller
rate restores feature diversity remains open. The separate
[inhibitory pilot](031_inhibitory_race_probe.md) used the original weight
update setting and reached 85.93% on MNIST validation at its stronger
inhibition setting. It changed both dynamics and decoding.

Reproduce each test cell with the following command, changing the dataset
directory and seed for each run. Raw results are in
`results/first_spike_rate_test_*.json`.

```sh
.venv/bin/python scripts/probe_first_spike_rate_screen.py --data data/mnist --seed 0 --rates 0 0.02 --test --output /private/tmp/first-spike-rate-test.json
```
