# Local memory in spiking networks

Current status (3 December 2026): see the
[team-run handoff](docs/handoff/2026-12-03_team_run/HANDOFF.md) for the full record.

- Spiking itself is not what limits accuracy here. Deterministic integrate-and-fire input coding removes almost
  all of the cost that Poisson spike sampling imposed.
- Label-free local rules (instar, SoftHebb-style, random feedback) do not beat sampled data patches. On
  CIFAR-10 they get worse with depth.
- A layer-local, label-derived three-factor rule with Kolen–Pollack learned feedback makes depth useful on
  CIFAR-10. Test accuracy is 62.7 / 66.2 / 69.1 / 71.0% at 1–4 layers (spiking, no augmentation, no
  backprop). Through the same readout it stays within about 3 points of a standard CNN trained by backprop
  (4 epochs).
- Random-feedback and shuffled-label controls are still pending, as are stronger backprop references. See
  [CIFAR local ladder](docs/experiments/team_cifar_local_ladder.md) and the
  [reference ladder](docs/experiments/team_cifar_reference_ladder.md).
- On SHD, online e-prop with learned feedback matches BPTT on the same small recurrent SNN. Both trail a GRU
  because the SNN is undertuned. See [SHD temporal track](docs/experiments/team_shd_temporal.md).

Earlier milestones: experiment 024 set a local rate baseline (96.30% MNIST, 84.71% Fashion-MNIST),
experiment 025 a spike-trace bridge, and experiment 026 failed at chance from prototype collapse.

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
- [Experiment 016 held-out glyph variants and paired reconstruction](docs/experiments/016_glyph_variants_reconstruction.md)
- [Experiment 017 fixed MNIST-14 paired denoising](docs/experiments/017_mnist14_paired_denoising.md)
- [Experiment 018 MNIST-14 competitive hidden assemblies](docs/experiments/018_mnist14_competitive_assemblies.md)
- [Experiment 019 all-digit MNIST-14 competitive assemblies](docs/experiments/019_mnist14_all_digits_assemblies.md)
- [Experiment 020 information-weighted assembly selection](docs/experiments/020_information_weighted_assemblies.md)
- [Experiment 021 sparse multi-winner assembly recall](docs/experiments/021_mnist14_multiwinner_assemblies.md)
- [Experiment 022 homeostatic competitive-assembly use](docs/experiments/022_homeostatic_assembly_use.md)
- [Experiment 023 learned local receptive-field inputs](docs/experiments/023_receptive_field_assemblies.md)
- [Experiment 024 local classifier review and benchmark](docs/experiments/024_local_classifier_review.md)
- [Experiment 025 spike-trace competitive encoder](docs/experiments/025_spike_trace_encoder.md)
- [Experiment 026 event-competitive encoder](docs/experiments/026_event_competitive_encoder.md)
- [Experiment 027 Forward–Forward SNN reproduction](docs/experiments/027_forward_forward_snn_reproduction.md)
- [Experiment 028 local depth scaling](docs/experiments/028_local_depth_scaling.md)
- [Experiment 029 continual or temporal advantage](docs/experiments/029_continual_or_temporal_advantage.md)
- [Research scaling assessment and four-gate programme](docs/research_scaling_assessment_2026.md)
- [Experiments 030–034 and first-spike probes](docs/experiments/) (first-spike / count-stop decoder efficiency track)
- [Team: conv spike patch features](docs/experiments/team_conv_spike_patch_features.md)
- [Team: event-WTA v2 (negative)](docs/experiments/team_event_wta_v2.md)
- [Team: two-layer conv stack](docs/experiments/team_conv2_stack.md)
- [Team: tuned MNIST/Fashion backprop baselines](docs/experiments/team_conv2_baselines.md)
- [Team: CIFAR-10 reference ladder](docs/experiments/team_cifar_reference_ladder.md)
- [Team: CIFAR-10 local Kolen–Pollack ladder](docs/experiments/team_cifar_local_ladder.md)
- [Team: SHD temporal track](docs/experiments/team_shd_temporal.md)
- [Team-run handoff (2026-12-03)](docs/handoff/2026-12-03_team_run/HANDOFF.md)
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
