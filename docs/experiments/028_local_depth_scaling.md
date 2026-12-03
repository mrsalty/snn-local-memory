# Experiment 028 — local depth scaling

## Purpose

Test the credit-assignment hypothesis directly: does a learned second or third
stage improve a reproducible local-learning reference, rather than merely adding
parameters or selection opportunities?

## Protocol

Use the successful experiment-027 reproduction as the fixed reference. Compare
one, two and three learned stages at predeclared width and data-exposure budgets.
For every cell include: the trained local model, a frozen/untrained-feature
control, and a matched-parameter backprop baseline. Select one configuration on
a validation split, then evaluate fixed seeds on untouched test data.

Report accuracy, per-stage activity/spike distributions, parameter count,
training exposure, latency and synaptic-event estimates. A depth claim requires
the same-direction improvement on at least two datasets and seeds; one selected
configuration is exploratory only.
