# Matched analog decoder control for the first-spike classifier

Experiment 032 compared learned and frozen first-spike feature banks. This
factorial control reuses those banks and also trains an analog competitive bank.
Each bank is independently evaluated with an analog cosine code and with the
original first-spike timing code. Both decoders use 512 features, retain 16,
grade the retained features against the next competitor, and normalize the
result before training the same local supervised readout.

All arms share the 54,000 / 6,000 train / validation split. Encoder initial
weights are the same seeded sample of normalized training images. Learned
feature banks see three passes of the same examples, and each readout sees
20 passes. Each model has 406,528 feature and readout weights. The two
encoder rules have different batch sizes, update magnitudes, and input
transforms. Their comparison therefore holds example exposure and model
capacity fixed without isolating the weight update rule. Holding the bank
fixed across decoders isolates the inference representation, with a readout
fit independently on each code. The comparison measures accuracy only.
A backpropagation model is a separate baseline from this local rate control.

Run from the root, substituting the desired dataset and seed:

```sh
.venv/bin/python scripts/probe_matched_rate_baseline.py --data data/mnist --seed 0 --output /private/tmp/matched-rate.json
```

Mean validation accuracy over seeds 0–2:

| Dataset | Bank | Cosine | Timing | Cosine minus timing |
| --- | --- | ---: | ---: | ---: |
| mnist | frozen | 94.27% | 93.79% | +0.48 pp |
| mnist | spike | 96.06% | 95.64% | +0.41 pp |
| mnist | rate | 96.31% | 95.86% | +0.44 pp |
| fashion-mnist | frozen | 82.51% | 81.07% | +1.44 pp |
| fashion-mnist | spike | 83.96% | 82.64% | +1.32 pp |
| fashion-mnist | rate | 84.00% | 82.79% | +1.21 pp |

Cosine coding was more accurate in every paired dataset, seed, and feature
bank cell. Under the timing decoder, the two trained banks gave similar
results. This supports evaluating the circuit for its event count and
accuracy tradeoff. On these static image tasks the timing representation
alone did not increase accuracy versus matched analog features.

The experiment-024 MLP has 407,050 parameters including biases, compared
with 406,528 here. Its backpropagation fits both layers with labels and
uses a different optimizer and architecture, so its official test scores
provide context rather than a paired validation contrast.

Raw results are in `results/matched_rate_*.json`.
