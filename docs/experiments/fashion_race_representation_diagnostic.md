# Fashion-MNIST first-spike representation diagnostic

This exploratory follow-up to experiment 031 recomputes the original first-spike
race on the 54,000-image training split and 6,000-image balanced validation
split, for seeds 0–2. The learned and frozen encoders use the same initial
weights and the same input-spike seeds. No test images were used.

| Measure | Frozen range | Learned range |
| --- | ---: | ---: |
| Validation accuracy | 80.57–81.40% | 79.72–80.25% |
| Effective validation feature use | 305.85–319.49 | 150.23–152.54 |
| Mean pairwise weight cosine | 0.589–0.607 | 0.527–0.538 |
| Between/within class feature variance ratio | 0.192–0.208 | 0.495–0.512 |

Effective use is the inverse sum of squared feature-use proportions, where use
counts how frequently a unit appears in the normalized top-16 latency code. It
is not a count of physical neurons or proof of a causal mechanism. Although all
512 features won at least once during training, the analogous effective count
of training wins was only 53.77–58.07, indicating very uneven competition.

Per-class recall changes are uneven. Across the three seeds, sandal recall
increases by 10.5–14.5 percentage points, while pullover falls by 6.3–8.2,
coat by 5.3–9.3, and shirt by 3.7–10.5. The remaining classes vary. Learning
does not collapse every class: it concentrates feature use and shifts which
classes are well represented. The higher global between/within ratio also shows
that this diagnostic is not a direct substitute for classification accuracy.
An adaptive training-only competition threshold is a reasonable hypothesis to
test, but these correlations do not prove that imbalance caused the regression.

Reproduce the full diagnostic with:

```sh
.venv/bin/python scripts/diagnose_fashion_race_representation.py
```

This uses centralized timing ranking, interpolation and normalized feature
vectors just as experiment 031 does. It is not a physical spike-circuit or
energy measurement. Class names follow the Fashion-MNIST label order.
