# Experiment 030 — event readout stability audit

## Correction to the interpretation of experiment 026

Experiment 026's chance-level validation screen cannot by itself establish that
the event features lost their class information. Its readout applies an update
rate of 1.0 to dense, unnormalized feature spike rates and does not check whether
its weights are finite. A diagnostic using the same feature dynamics and readout
demonstrates numerical divergence. This is a plausible confound, not proof that
every original screen run diverged: the original weights were not retained and
the diagnostic below does not reproduce the original feature-learning run.

The circuit also applies inhibition one time step after a feature spike and
uses only a binary any-spike signal; simultaneous feature spikes are therefore
not inhibited within that step. This is an architectural observation, not an
independent causal diagnosis of the screen.

## Reproducible diagnostic

Run from the repository root, with the MNIST training files in `data/mnist`:

```sh
.venv/bin/python scripts/audit_event_readout.py
```

Using float32 CPU with PyTorch 2.14.0, four threads and seed 0, the script
initializes 512 centroids from the first 4,096 training-split examples. It does
not train the encoder. It computes event rates with 8 steps, threshold 4 and
inhibition 1, and trains the experiment-026 delta readout for 20 epochs. The
comparison uses the same feature rates but L2-normalizes each example before
training and evaluation.

| Diagnostic | Result |
| --- | ---: |
| Mean feature spike rate | 0.6171 |
| Active features per example, mean | 496.35 / 512 |
| Largest eigenvalue of the training rate Gram matrix | 220.46 |
| Raw-rate readout: finite weight fraction | 0.0 |
| Normalized-rate readout: finite weight fraction | 1.0 |
| Normalized-rate readout: validation subset accuracy | 88.45% |

The first 2,000 entries of the validation split are grouped by class: 600 each
for digits 0–2 and 200 for digit 3. This is not a representative ten-class
validation accuracy. The raw-rate readout produces NaNs, so its reported
30% argmax accuracy is an artifact of class ordering, not a meaningful result.
The leading eigenvalue is a full-batch diagnostic; minibatch ordering and
variance also affect the actual update dynamics.

The normalized readout shows that these *initial, untrained* features preserve
some useful information. It does not show that experiment 026's trained encoder
is competitive, or that normalization alone meets its original gate. A valid
follow-up should rerun the full validation protocol, verify finite values, compare
trained and identically initialized untrained feature banks, and keep test data
separate from configuration selection. Normalization is a population operation
and should not be mistaken for an implementation of a local spiking circuit.
