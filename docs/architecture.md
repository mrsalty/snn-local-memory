# V0 architecture

The reviewed design is a small CPU research simulator. M0–M3 are implemented;
later rows are contracts for future milestones.

| Milestone | Module, when needed | Responsibility |
| --- | --- | --- |
| M0, implemented | `snn/lif.py` | Homogeneous parameters, explicit state, pure one-step LIF transition |
| M1, implemented | `snn/network.py` | Seeded topology, edge tensors, E/I signs, delayed propagation, synaptic state |
| M2, implemented | `snn/plasticity.py` | Fixed, symmetric Hebbian and asymmetric STDP updates on existing E→E edges |
| M3, implemented | `snn/encoding.py` | Seeded feature partition, grid patterns and unique two-feature cues |
| M3, implemented | `snn/experiment.py` | Pattern construction, fixed encoder, numeric stimuli, training/recall orchestration, recordings |
| M3, implemented | `snn/evaluation.py` | Population rates, reconstruction metrics and seed-level summaries |
| M3, implemented | `snn/decision.py` | Cross-seed report, paired bootstrap and pre-registered decision criteria |
| M3, implemented | `snn/plotting.py` | Small plotting functions for recorded data |

No base classes, plugin registry, callbacks, optimizer, device abstraction or
one-object-per-neuron representation. The dependency direction is experiment →
network → LIF/plasticity. Evaluation consumes recordings; the core never imports it.

## M0 contract

`LIFParameters` is an immutable scalar configuration. All cells share its values;
there is no need for threshold[N] until heterogeneity is an experimental variable.
`LIFState` holds voltage[N] and int64 refractory-count[N]. `initial_state` creates
fresh CPU state at rest. `step(state, drive_mv, parameters)` returns a new state
and bool spikes[N]. It neither aliases output state with input nor mutates input.
Frozen dataclasses do not make their contained tensors immutable to the caller.

Drive must be finite, shape [N], and exactly match voltage dtype. Silent
broadcasting, automatic dtype/device conversion, differentiable inputs and invalid
state are rejected. Float64 is the reference; float32 is supported, not asserted
to have identical spike times. No random numbers or process-wide PyTorch settings
are used. The function validates inputs on each step; optimize only if profiling
shows a reason. Callers own loops and recordings; no simulation framework is needed.

## Network state and topology (M1, implemented)

Reference size: 400 neurons, with indices 0–319 excitatory and 320–399 inhibitory.
For each target, independently sample 40 E and 10 I sources uniformly without
replacement, excluding itself. Directed edge count is 20,000, about 12.5% of
possible non-self edges. Fan-in is fixed; fan-out is variable. An explicit local
`torch.Generator` owns topology randomness. Do not allocate an N×N adjacency matrix
or choose edges using patterns. Validate unique edges, signs, degrees and bounds.

Use source[M]/target[M] int64 and weight[M] float64. Source type determines sign;
only E→E magnitudes change. Signed weights represent current-like drive increments
in mV, not conductances. Fixed initial weights: E→E +0.5 mV, E→I +2 mV, I→any
−4 mV. Equal values isolate topology and learning before weight heterogeneity.
E→E bounds [0, 8] mV are provisional experimental settings, not a stability proof.

Additional fast state is a decaying recurrent drive[N] and a short spike history
for a fixed physical 1 ms delay. No self edges, multiple contacts, heterogeneous
delays, structural plasticity or hidden feature-specific connectivity. M1 has no
learning traces; M2 can add O(N) traces because all edges share delay/timescales.

At boundary t_n, M1 delivers source spikes from t_n−1 ms, decays/adds synaptic
drive and integrates membrane to t_(n+1). Events produced by that integration are
timestamped t_(n+1) and cannot propagate earlier than their delay. M2 will insert
its local update between delivery and integration, using weights before that update
for M1's arrival calculation. The precise equations and zero-lag convention are in
[theory](theory.md). No same-step cascade.

Sparse reductions may later require different deterministic algorithms on GPU.
CPU execution and explicit seeds do not promise bitwise reproducibility across
PyTorch releases or platforms. Save generated topology and stimuli for exact replay.

## Local learning boundary (M2, implemented)

`PlasticityState` holds a persistent edge-aligned weight vector and O(N)
pre/post traces. `NetworkState` remains fast neural state only; reset it between
trials while preserving a `PlasticityState`, then call `reset_traces` to clear
within-trial learning history. `Network.step_with_plasticity` first performs M1
delivery with the state weights and then calls the local updater with delayed
source arrivals and newly emitted postsynaptic spikes. Consequently propagation
uses the pre-update weights.

The plasticity function receives only existing edge weights, source/target indices,
pre-arrival and post-spike traces, spikes and scalar rule parameters. It cannot
access feature maps, pattern IDs, expected outputs, recall scores or labels.
Local bounds use only the current synapse. There is no global weight normalization.
Only E→E weights can change; E→I and all I-outgoing weights remain exact.

`fixed` leaves all weights unchanged while optionally recording traces;
`hebbian` uses timing-symmetric earlier pre/post traces; `stdp` potentiates earlier
pre-before-post pairs and depresses earlier post-before-pre pairs. Current events
are added only after the update, excluding zero-lag pairs. `learning_enabled=False`
returns the exact plasticity state, freezing both weights and traces.

Training will supply full patterns as input; it will never supply a desired neural
response. Retrieval will supply only the cue. A fixed phase switch enables training
updates and disables them at recall; it conveys no error or answer. Freeze all
weights for every evaluation arm, including STDP. Any future homeostasis must also
be frozen or explicitly studied as test-time adaptation.

## Experiment and observability boundary (M3)

The harness owns pattern membership, the feature partition, local random generators
for topology/encoding/order/input/controls, and the ground truth. It converts active
feature sets into numeric input arrays before calling the simulator. The decoder
reads recordings after a trial. Metrics never feed back into a running network.
No top-k selection, desired activity mask or target-dependent inhibition is allowed.

Reset voltage, refractory counters, spike history, synaptic drive and plasticity
traces before each training presentation and every recall trial; retain weights.
This deliberate episodic simplification prevents cross-trial associations and
residual activity. Continuous-stream learning is a later different experiment.

Write one machine-readable configuration and summary per run, seeds and software
versions, the generated graph/feature map, starting/final weights and trial metrics.
Save representative raw spikes for the first prespecified seed and trial, plus
all instability cases; never select only attractive plots. Plot raster, population
rates with phase boundaries, and initial/final E→E weight distributions. Record
total E/I rates, population sparsity and weight saturation each presentation;
full weight-history movies and dashboards wait.

## Rejected or deferred choices

- A dense matrix would simplify algebra but is unnecessary at fixed fan-in.
- Brian2/NEST and similar packages may validate behavior; none implements the core.
- Global winner selection could manufacture pattern sparsity; fixed local inhibition
  is an explicit testable alternative, not guaranteed to stabilize this graph.
- Normalization, adaptive thresholds and homeostasis introduce additional interacting
  rules before the basic learning comparison is understood.
- A hidden representational layer would conflate encoding and association learning.
- GPU/CUDA/C++ and elaborate checkpointing wait for scientifically useful dynamics.

See [design review](design-review.md) for the original proposal, assessment,
decision and reasoning for each change.
