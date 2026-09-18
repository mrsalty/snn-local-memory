# Local memory in spiking networks

Can useful persistent representations and memories emerge in a sparse recurrent
neural network through local activity-dependent plasticity, without backpropagation?

This is a small research repository for investigating that question with explicit
equations, controlled experiments and inspectable dynamics. The first hypothesis
is narrower: repeated co-activation can modify local synapses so that partial
cues recruit missing features of a learned pattern. A failed hypothesis is useful.

This is not a production simulator, an SNN framework, a semantic model, or evidence
of intelligence or biological memory. The initial encoder supplies representations;
experiment 001 tests associations between them, not representation learning.

## Current status

**M3:** CPU tensor LIF mechanics, fixed sparse E/I recurrence, local bounded E→E
plasticity, plus the experiment 001 harness — a fixed anonymous feature encoder,
numeric Poisson stimuli, training/recall orchestration, paired control arms, an
external decoder/metrics module and small plots. The implemented rules are fixed
weights, symmetric trace-Hebbian learning and pair STDP; each can be frozen
exactly. There is still no learned-memory result: the full 20-seed evaluation and
decision analysis have not been run, and a negative outcome is a valid result.

## What “LIF” means

**LIF** means **Leaky Integrate-and-Fire**, a deliberately simple model of a
spiking neuron. Each neuron accumulates its numeric input as a membrane voltage
(integrate). In the absence of input, that voltage relaxes towards a resting value
(leaky). When it reaches a threshold, the neuron emits a discrete spike (fire),
then resets and is briefly clamped during a refractory period.

Here LIF provides the minimum event-based dynamics needed to study sparse
recurrence and future local synaptic learning. It does not model an action
potential waveform, dendrites, conductances, adaptive thresholds, or the full
biophysics of a biological neuron. The implemented equations, units and event
timing are documented in [theory](docs/theory.md#1-units-and-subthreshold-dynamics).

## What “E” and “I” mean

**E** and **I** label fixed excitatory and inhibitory source neurons. An E neuron
adds positive recurrent drive through every outgoing synapse when it spikes,
making target firing more likely. An I neuron adds negative drive through every
outgoing synapse, making target firing less likely. The source identity fixes this
sign: E→E and E→I weights are nonnegative; I→E and I→I weights are nonpositive.

This is a current-like engineering abstraction, not a conductance or
neurotransmitter model. The initial sparse graph assigns E/I identities by index;
it does not infer them from data. Only E→E weights are plastic in M2/M3. All
other weights remain fixed, so inhibition provides activity competition without a
label-aware winner-selection mechanism.

## Design

The network uses sparse directed edge lists, fixed E/I identities and bounded
local E→E learning. Fixed weights, symmetric Hebbian learning and pair STDP are
implemented as comparable rules. A static partition of excitatory cells will
encode anonymous features; neither feature identity nor expected answers enter the
neural system. The simulator accepts only numeric drive and local state. External
evaluation will receive spike recordings and compute metrics afterward.

The first planned experiment uses eight balanced four-feature patterns and unique
partial cues. It tests completion while cued separately from autonomous post-cue
activity. Fast state is reset before recall, plasticity is frozen, and false
positives and control conditions are mandatory. Persistent weights are not the
same as persistent firing. See the [protocol](docs/experiments/001_associative_memory.md).

## Install and test

Use Python 3.12 or newer with a compatible PyTorch wheel. CPU float64 is the
reference; GPU execution is not supported in M1. From this directory:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

Minimal example (drive is resistance times current, in mV, not amperes):

```python
import torch
from snn import LIFParameters, initial_state, step

p = LIFParameters()
state = initial_state(3, p)
drive = torch.tensor([0.0, 10.0, 25.0], dtype=torch.float64)
for tick in range(100):
    state, spikes = step(state, drive, p)
    if spikes.any():
        print((tick + 1) * p.dt_ms, spikes.nonzero().flatten().tolist())
```

For a voltage trace and spike raster of independent neurons:

```sh
.venv/bin/python -m pip install -e '.[viz]'
.venv/bin/python examples/lif_response.py
```

This saves `outputs/lif_response.png`; it is a mechanics illustration, not a
memory experiment. Dependency ranges in `pyproject.toml` are compatibility bounds,
not an exact reproduction environment. Record `pip freeze`, Python/PyTorch
versions, platform, config and source revision with future experiment outputs.
The environment used for M0 verification is recorded in
[docs/m0-validation.md](docs/m0-validation.md); M1 topology and recurrent
propagation checks are recorded in [docs/m1-validation.md](docs/m1-validation.md);
M2 local-learning checks are recorded in [docs/m2-validation.md](docs/m2-validation.md);
M3 experiment-harness checks are recorded in [docs/m3-validation.md](docs/m3-validation.md).

## Reading order

- [Design review and changes from the proposal](docs/design-review.md)
- [Architecture and milestone boundaries](docs/architecture.md)
- [Equations, units and limitations](docs/theory.md)
- [Experiment 001 protocol](docs/experiments/001_associative_memory.md)
- [M3 experiment-harness validation](docs/m3-validation.md)
- [Roadmap](ROADMAP.md)

Runtime code is in `src/snn/lif.py`, `src/snn/network.py` and
`src/snn/plasticity.py`; the experiment harness is in `src/snn/encoding.py`,
`src/snn/experiment.py`, `src/snn/evaluation.py` and `src/snn/plotting.py`, with
the cross-seed report and decision criteria in `src/snn/decision.py`. Mechanics
tests are in `tests/`. Documentation describes later modules explicitly as
planned. Nothing is created merely to fill out a framework structure.
