# Experiment 004 — covariance-based local learning

Status: **development-seed pilot in progress; no held-out result claimed**.

Experiment 003 showed that the existing wiring can complete a pattern when the
right E→E weights are supplied by hand. This experiment asks whether a local
rule can build useful structure instead.

## Mechanism under test

Only existing E→E synapses change. Each neuron keeps three local values during
training: a fast trace of recent presynaptic arrivals, a fast trace of recent
postsynaptic spikes, and a slower running average of its own event rate. The
fast traces decay with 20 ms time constants; the rate averages decay with a
100 ms time constant and carry across presentations. The rate average is one
number per neuron, not an encoded pattern or access to a target answer.

For an E→E edge from neuron j to i, the update at a local arrival/spike boundary
is proportional to:

```
post event × (recent pre trace − expected pre trace)
+ pre arrival × (recent post trace − expected post trace)
```

The expected trace is calculated from that endpoint's own slow event-rate
average. Connections gain strength when their endpoint activity is more
correlated than usual, and lose strength when the trace is below that local
baseline. Weights are then clipped to the pre-existing 0–8 mV range. Current
same-boundary events do not form a pair, as in the prior pair rules.

This is a simplified, endpoint-local covariance rule. It neither reads feature
labels, pattern membership, scores, losses, nor any global activity measure.

## Comparisons and screening

The covariance arm is compared with no-update, original positive-only Hebbian,
its schedule-scrambled version, a per-target shuffled covariance-weight control,
and a covariance no-recurrence control. All recall runs reset fast state and
freeze plasticity.

The first development screen uses seeds 0–2 and one retrieval realization per
cue, to identify a candidate learning-rate range. Values are exploratory and
all results will be retained. The first two single-seed anchors are 0.01 mV
(no completion) and 0.1 mV (global activation); the next screen therefore tests
the intervening values 0.02, 0.04 and 0.06 mV. This choice is explicitly
post-hoc exploration, not confirmation.

```sh
.venv/bin/python -m snn.experiment --seed 0 --covariance-learning \
  --eta-covariance-mv 0.04 --retrieval-trials 1 \
  --output outputs/experiment-004-pilot
```

Before any confirmation run, select one setting and record the decision. A fresh
seed range, such as 200–219, is required because 100–119 has already been used
for experiments 001 and 002. The confirmation restores five recall realizations
per cue and applies the original recovery, false-positive and stability gates.

## Initial development evidence

Seed 0 with the full 20-epoch protocol and one realization per cue:

| covariance learning rate | recovery | FPR | mean E rate | largest 50 ms E rate | interpretation |
| --- | --- | --- | --- | --- | --- |
| 0.01 mV | 0 | 0 | 1.79 Hz | 335.1 Hz | too weak at recall; training bursts |
| 0.02 mV | 0 | 0 | 1.91 Hz | 16.1 Hz | too weak |
| 0.04 mV | 0 | 0 | 1.83 Hz | 335.1 Hz | training bursts; no recall |
| 0.06 mV | 0 | 0 | 1.81 Hz | 335.9 Hz | training bursts; no recall |
| 0.10 mV | 0.865 | 0.851 | 203.7 Hz | 335.1 Hz | global activation |

None of the screened values produce selective completion on seed 0. The current
covariance implementation is therefore a negative development result, not a
candidate for further seed screening or held-out confirmation. Its sharp jump
from silence to global activation means that this particular local baseline
mechanism does not solve the gain/selectivity problem.
