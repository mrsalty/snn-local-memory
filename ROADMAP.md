# Roadmap and gates

The research objective is local emergence of persistent representations and
memories. V0 only tests associations among fixed supplied representations.
No milestone depends on producing a positive memory result.

| Milestone | Scope | Gate |
| --- | --- | --- |
| M0 — implemented | LIF state and constant-drive stepping; explicit units, spikes/reset/refractory behavior; analytical tests and optional mechanics plot | Unit tests, numerical reference checks and package checks pass |
| M1 — implemented | Fixed sparse E/I topology, delayed synaptic drive and recurrent stepping | Hand-calculated propagation/delay tests, sign/degree/duplicate invariants, deterministic topology and timestep checks pass |
| M2 — implemented | Fixed, bounded symmetric Hebbian and pair STDP rules | Isolated causal/anti-causal/zero-lag tests, clipping, locality, freeze and reproducibility checks pass |
| M3 — implemented | Versioned experiment 001, static features, independent evaluator, paired controls and saved artifacts | Protocol implemented faithfully; seed-level report, nulls and negative results retained |
| M4 — deferred | Robustness, interference, capacity, forgetting, code overlap and continuous exposure | Change one factor at a time; distinguish exploratory from held-out confirmation |
| M5 — deferred | Profile useful workloads; evaluate GPU execution | CPU/GPU numerical and scientific agreement; measured scaling justifies added complexity |

**M3 is implemented.** The V0 design is documented through M3; the experiment
protocol, fixed encoder, evaluation metrics, controlled runs, recorder and
cross-seed decision criteria are in `src/snn/`. No further module stubs are
required. Unsuccessful associative retrieval is a valid M3 outcome. What remains
before moving to M4/M5 is to run the full 20-seed evaluation (root seeds
100–119) and the Δt = 0.5 ms replication, then apply the decision criteria in
`src/snn/decision.py`, as recorded in
[docs/m3-validation.md](docs/m3-validation.md). Representation learning requires
a separately designed later experiment; it is not implied by successful
completion of the experiment with the fixed encoder.
