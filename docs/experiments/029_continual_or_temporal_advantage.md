# Experiment 029 — continual or temporal advantage

## Purpose

Identify a concrete setting in which local state and event-driven computation
may provide a useful advantage beyond static image accuracy.

## Candidate benchmark and decision before implementation

The default benchmark is class-incremental Split-MNIST or Split-Fashion-MNIST:
classes arrive sequentially, earlier training examples are unavailable except
for a predeclared replay budget. Compare online local learning with an online
backprop baseline under equal parameter, data-pass and replay budgets.

Predeclare final accuracy, average accuracy after every task, forgetting,
adaptation examples, and retained state size. A positive result needs either
better retention/adaptation at matched accuracy or lower measured latency/event
cost at comparable retention. If the chosen implementation instead uses an
event-stream task, it must preserve the same comparison and budget contract.
