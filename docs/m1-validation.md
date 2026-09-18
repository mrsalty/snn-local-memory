# M1 validation record

M1 adds a fixed sparse recurrent network to the verified M0 LIF core. It does not
add plasticity, an encoder, an experiment harness, labels, a decoder or any claim
of associative memory.

## Implemented contract

`snn.network.Synapses` stores source[M], target[M] and weight[M] tensors. It
requires sorted unique directed edges, no self edges, CPU tensors, finite fixed
weights and signs determined by source cell identity. `random_synapses` uses an
explicit local CPU generator: for every target it samples 40 E sources and 10 I
sources without replacement, excluding itself. The default 320 E + 80 I graph has
20,000 edges; fan-in is fixed and out-degree is intentionally variable.

`Network` stores graph/configuration and `NetworkState` stores only fast state:
M0 neuron state, decaying recurrent drive and a bool spike history. A step decays
the prior drive, delivers delayed arrivals with the current fixed weights, adds the
per-step external drive, advances the LIF state, then appends endpoint spikes. For
the 1 ms default, an event at 10 ms arrives at the 11 ms boundary and first changes
membrane integration ending at 12 ms. This ordering rules out a same-step cascade.
`initial_state()` resets all fast state without changing the graph/weights.

The current sparse implementation uses `index_add_` over the edge list. It stores
O(N+M+D×N) state, where D is delay steps. Topology construction avoids an N×N
matrix but independently permutes candidate source pools for each target; it is
therefore not an asymptotically optimized graph builder. CPU float64 is the
reference. Input/state validation is intentionally strict and no global RNG,
autograd graph or process-wide torch configuration is used.

## Verification

Run from the repository root after installing `.[dev]`:

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Observed result on 2026-09-18: **68 passed** in 0.65 s; lint and formatting passed.
The M1 additions test:

- default reference edge count, fixed E/I fan-in, no duplicates/self edges, sorted
  canonical order and initial signs/weights;
- determinism for an explicit seed and preservation of the global PyTorch RNG;
- zeroed fast-state recreation without changing weights;
- a hand-constructed E→E event path with the declared 1 ms delay and no same-step
  cascade;
- a refined 0.5 ms timestep retaining a physical 1 ms delay;
- exact synaptic-drive decay and target-wise summation;
- inhibitory arrivals blocking an otherwise threshold-crossing external drive;
- invalid topology/configuration/state rejection; and
- no state/input/weight mutation, autograd graph or random-number consumption by
  a recurrent step.

Tests establish the stated discrete mechanics, not numerical equivalence to a
conductance model, platform-independent sparse reductions, dynamic stability or
memory retrieval. M2 must add isolated tests for trace ordering, causal and
anti-causal updates, zero-lag exclusion, bounds, frozen weights and locality before
any memory experiment is run.
