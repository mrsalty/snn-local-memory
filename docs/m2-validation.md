# M2 validation record

M2 implements local, bounded learning mechanics on the M1 sparse graph. It does
not implement stimuli, feature populations, labels, a decoder, retrieval metrics,
or an associative-memory result.

## Implemented contract

`PlasticityState` contains an edge-aligned persistent weight vector plus one
pre-arrival and one postsynaptic-spike trace per neuron. Its initializer copies the
M1 weights; `reset_traces` preserves those weights and clears traces. All source
and target identifiers remain in the immutable M1 topology.

At a network boundary, `Network.step_with_plasticity` obtains delayed source
arrivals, propagates them with the persistent pre-update weights, advances LIF
neurons, then gives the arrivals and endpoint spikes to `plasticity.update`.
Trace decay precedes both the local weight update and addition of current events.
Consequently, events that occur in the same discrete bin make no pair update.
This is a declared discretization convention, not a biological claim.

Only existing E→E edges can change. The fixed rule changes no weights. The
symmetric Hebbian rule adds η_H(s_i x̄_j + a_j z̄_i). Pair STDP adds
η_+s_i x̄_j − η_-a_j z̄_i. Both update only from the source's delayed arrival,
the target's emitted spike, the synapse's own weight and scalar rule settings.
E→E weights are projected to configured nonnegative bounds for learning rules;
E→I and every inhibitory-source edge remain unchanged. Fixed weights are never
projected, so the control is genuinely fixed. There is no decay, normalization,
optimizer, gradient, error signal, feature ID or evaluation result.

When `learning_enabled=False`, the updater returns the exact same plasticity state:
weights and traces cannot change during retrieval. This is stricter than merely
not changing weights. A later experiment should reset neural fast state and traces
before a retrieval trial while retaining the learned weight vector.

## Verification

Run from the repository root:

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

The M2 additions verify copied/persistent weights, trace reset, symmetric Hebbian
potentiation, causal STDP potentiation, anti-causal STDP depression, zero-lag
exclusion, unequal trace decays, E→E clipping, immutability of nonplastic edges,
a genuinely fixed baseline, exact freeze behavior, pre-update weight use by the
network, invalid-state/parameter rejection, input non-mutation, no autograd graph
and no global random-number consumption. On 2026-09-18, the complete suite passed:
**86 tests in 0.70 s**. Ruff lint, formatting and `pip check` also passed.

These tests establish the local discrete update rules. They do not establish that
the parameters produce stable activity, useful memories, pattern completion, or a
biologically faithful synapse. M3 must implement the pre-registered protocol and
all controls before interpreting any learning result.
