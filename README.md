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
- [Experiment 002 homeostatic scaling](docs/experiments/002_homeostatic_scaling.md)
- [Experiment 003 oracle-weight probe](docs/experiments/003_oracle_weight_probe.md)
- [Experiment 004 covariance learning](docs/experiments/004_covariance_learning.md)
- [Experiment 005 selective inhibition](docs/experiments/005_selective_inhibition.md)
- [Literature options for spiking associative memory](docs/literature/associative_memory_options.md)
- [Experiment 006 BCPNN rate baseline](docs/experiments/006_bcpnn_rate_baseline.md)
- [Experiment 007 spiking BCPNN](docs/experiments/007_bcpnn_spiking.md)
- [Experiment 008 spiking BCPNN capacity](docs/experiments/008_bcpnn_capacity.md)
- [Experiment 009 modular hidden population](docs/experiments/009_bcpnn_hidden.md)
- [Experiment 010 hidden-population task-shaping check](docs/experiments/010_bcpnn_partition.md)
- [Experiment 011 sparse multi-winner code](docs/experiments/011_bcpnn_sparse.md)
- [Experiment 012 sparse-code screen and freeze](docs/experiments/012_bcpnn_sparse_screen.md)
- [Experiment 013 cardinality-free read-out](docs/experiments/013_k_free_readout.md)
- [Experiment 014 shared metrics and interaction](docs/experiments/014_bcpnn_metric_and_interaction.md)
- [Experiment 015 recurrence and glyph benchmark](docs/experiments/015_bcpnn_recurrence_and_glyphs.md)
- [Spiking BCPNN design note](docs/spiking-bcpnn-design.md)
- [M3 experiment-harness validation](docs/m3-validation.md)
- [Roadmap](ROADMAP.md)

Runtime code is in `src/snn/lif.py`, `src/snn/network.py` and
`src/snn/plasticity.py`; the experiment harness is in `src/snn/encoding.py`,
`src/snn/experiment.py`, `src/snn/evaluation.py` and `src/snn/plotting.py`, with
the cross-seed report and decision criteria in `src/snn/decision.py`. The
standalone BCPNN references are `src/snn/bcpnn.py` (rate baseline) and
`src/snn/bcpnn_spiking.py` (modular spiking), which do not import the LIF
circuit. Mechanics tests are in `tests/`. Documentation describes later modules
explicitly as planned. Nothing is created merely to fill out a framework
structure.

## Running the full experiment

The reference evaluation runs 20 root seeds (100–119) plus the Δt = 0.5 ms
replication. A parallel driver runs the independent seeds across cores with
bit-identical results:

```sh
.venv/bin/python scripts/run_experiment_batch.py --start 100 --count 20 --workers 8
```

Experiment 001 returned a negative result (nonspecific Hebbian saturation).
Experiment [002](docs/experiments/002_homeostatic_scaling.md) adds a
homeostatic-scaled arm; run it with `--homeostatic-scaling`.
