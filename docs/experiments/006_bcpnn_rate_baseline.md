# Experiment 006 — BCPNN rate baseline

Status: **mechanics baseline**.

The published BCPNNSim code requires CUDA/MPI and implements a larger Poisson-
spiking, structural-plasticity MNIST system. This CPU experiment does not claim
to reproduce it. It tests the core local BCPNN probability-ratio association
rule on our eight binary grid patterns before attempting a spiking architecture.

Each feature stores its marginal activity probability `p_i`; each pair stores
its joint probability `p_ij`. The effective connection is
`log(p_ij / (p_i p_j))`: positive when features co-occur more than chance and
negative when they co-occur less. Two cue features are clamped; all other
feature probabilities are updated repeatedly from the learned weights and prior
biases. No pattern labels enter recall.

Run:

```sh
.venv/bin/python scripts/run_bcpnn_probe.py
```

## Result

On all 48 two-feature cues the rate baseline completes every pattern exactly
(`exact_completion = 1.0`). The learned positive association is `log 2 ≈ 0.693`
for a same-row pair and a never-co-occurring pair is strongly negative
(`≈ −11.04`, bounded by the `epsilon` floor). This confirms the BCPNN
probability-ratio rule itself on the task.

The spiking follow-on, which adds Poisson spikes and modular competition as a
separate model class, is [experiment 007](007_bcpnn_spiking.md). Neither result
validates LIF dynamics, hidden representations, structural rewiring, or the
published MNIST system.
