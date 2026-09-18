# Design review of the original proposal

Status: reviewed V0 design; only M0 is implemented. Numerical defaults below
are hypotheses, not fitted values or evidence of memory. The original research
objective is preserved: can useful persistent representations and memories
emerge in a sparse recurrent network through local activity-dependent plasticity,
without backpropagation?

## 1. Scope of the claim

**Proposal:** repeated co-activation learns associations and possibly persistent
representations.

**Assessment:** a fixed population code supplies the representations. Success
would demonstrate learned associations between supplied representations, not
representation discovery, semantic understanding, or biological memory.

**Decision:** keep the broad question, narrow experiment 001 to association
learning. Define persistence as retained synaptic information across complete
resets of fast state. Study ongoing activity separately.

**Reasoning:** retained weights and sustained firing are different hypotheses;
conflating them makes both positive and negative results hard to interpret.

## 2. Technology and repository size

**Proposal:** Python 3.12+, PyTorch, NumPy, Matplotlib, pytest; many subpackages.

**Assessment:** tensors are appropriate, but GPU compatibility is not evidence of
speed or deterministic execution. Separate encoder/decoder/metric class
hierarchies would obscure a small experiment.

**Decision:** retain Python and PyTorch; CPU float64 is the reference, float32 an
explicit option. No autograd. Pytest and Ruff are development dependencies;
Matplotlib is an optional plotting extra. No direct NumPy dependency until needed.
Use a flat `snn` package, adding modules only when implemented.

**Reasoning:** one tensor backend and simple functions minimize conversions and
hidden state. Future GPU work requires numerical and scientific equivalence
checks, not merely moving tensors to a device.

## 3. Neuron model and integration

**Proposal:** tensor LIF neurons with potentials, thresholds, refractory and spike
state.

**Assessment:** LIF is enough to test integration and spike-mediated interaction.
An unspecified integrator, units, threshold comparison, refractory rounding or
event schedule can change plasticity results.

**Decision:** homogeneous fixed parameters, explicit mV/ms units, resistance-scaled
drive in mV, exact subthreshold integration for drive held constant over each
step. Test threshold at the endpoint using `>=`, hard reset, and clamp for an
integer number of subsequent steps. Reject non-grid refractory durations. Return
spikes as events, not a redundant persistent M0 state variable.

**Reasoning:** analytical reference solutions are available. Exact subthreshold
integration does not make spike times exact: events remain grid-quantized. No
adaptive thresholds, conductance channels, dendrites or within-step multiple
spikes. [LIF foundations](https://neuronaldynamics.epfl.ch/online/Ch1.S3.html).

## 4. Sparse connectivity

**Proposal:** random sparse source/target/weight tensors.

**Assessment:** independent edge sampling produces variable fan-in and potentially
isolated cells; dense generation followed by sparsification wastes memory.
Directed connectivity does not have the symmetry used in classical attractor
arguments.

**Decision:** retain edge lists; uniformly sample fixed incoming counts from E and
I pools without replacement per target, excluding self edges. No duplicate edges;
out-degree varies. No pattern-aware wiring, forced reciprocity or rewiring.
Sort edges once by target then source. M1, not M0, owns this code.

**Reasoning:** comparable input budgets reduce one source of between-neuron
variation. E/I pool exclusion must happen before sampling. Measure actual
degrees and feature-to-feature connectivity; do not redraw poor graphs based on
recall. Storage is O(N + M), though naive sampling can still cost O(N²) time.

## 5. Excitation, inhibition and stability

**Proposal:** decide whether inhibition, bounds, normalization, homeostasis and
decay are needed.

**Assessment:** recurrent excitation plus potentiation can lead to broad activation.
Bounds prevent unbounded weights, not runaway firing or loss of selectivity.

**Decision:** plan fixed E/I cell identities and signed outgoing synapses; only
E→E weights learn. Add one fixed inhibitory population in M1. Keep E→I and all
I-outgoing edges fixed. Use nonnegative bounded E→E weights. No adaptive
thresholds, homeostasis, weight normalization or weight decay in V0.

**Reasoning:** explicit inhibition provides activity competition through the same
local propagation mechanism, without a label-aware winner selector. Its settings
may fail; that is measured. Global normalization is not a strictly synapse-local
operation. Decay would add a retention timescale before retention is understood.
Saturation and activity instability are reportable outcomes, not triggers for
automatic rescue mechanisms.

## 6. Delays and synaptic effects

**Proposal:** unspecified delay and synaptic propagation model.

**Assessment:** instantaneous cascades within a step cause update-order artifacts.
Raw spike impulses and currents have different units and timestep scaling.

**Decision:** M1 uses one fixed 1 ms transmission delay and exponentially decaying
current-like drive, with a documented discrete schedule. No delay distribution.
The drive is held during the membrane step; timestep refinement is required.

**Reasoning:** causality and current duration become explicit without an event
queue framework. Delay remains 1 ms when refining the timestep; changing it to
one smaller step would change the model.

## 7. Local learning

**Proposal:** STDP, possibly compared with fixed weights and Hebbian learning.

**Assessment:** classical asymmetric pair STDP can encode temporal order; unordered
co-occurrence does not guarantee net potentiation. Identical input can synchronize
neurons, making same-bin conventions dominate. Additive Hebbian growth also
saturates and strengthens frequent distractors.

**Decision:** compare fixed weights, bounded symmetric spike-trace Hebbian
potentiation (primary), and bounded additive pair STDP (secondary). Use old,
decayed traces before adding current spikes; exclude zero-lag pairs in both rules.
Use independent input spike streams per neuron. Freeze every weight at retrieval.

**Reasoning:** the symmetric rule directly tests unordered association, while STDP
tests the extra timing hypothesis. Neither guarantees an attractor. Equal bounds,
exposures and initial graphs make comparisons interpretable; identical learning
rates do not equalize the effective amount of learning. Report weight-change
magnitudes and firing rates. Rules are abstractions, not a reproduction of a
particular synapse. See [models of Hebbian learning and STDP](https://neuronaldynamics.epfl.ch/online/Ch19.S2.html)
and [Bi & Poo (1998)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6793365/).

## 8. Encoding and dataset identifiability

**Proposal:** nonoverlapping random populations for symbolic features such as RED.

**Assessment:** this isolates association learning but semantic words invite
overinterpretation. One pattern has no meaningful interference or distractor test.
If the same cue belongs to several memories, unique completion is not identifiable.

**Decision:** use 16 anonymous features and an equal-sized partition of excitatory
neurons from a seeded permutation. Eight four-feature patterns are the rows and
columns of a 4×4 feature grid. Each feature occurs twice; two-feature cues are
unique because two different patterns share at most one feature.

**Reasoning:** balanced marginals rule out simple feature-frequency explanations.
There are always 12 absent distractor features. Keep an explicit empty-cue control.
One-feature cues are ambiguous and belong in a separate later analysis. No learned
encoder, extra hidden population, semantic information or injected pattern weights.

## 9. Retrieval and persistent activity

**Proposal:** short cue, remove input, observe autonomous completion.

**Assessment:** this bundles storage, access and autonomous maintenance. A network
may recruit missing features only while cued; silence afterward need not refute
storage. Immediate post-cue firing can come from residual drive or voltage.

**Decision:** primary endpoint is missing-feature recruitment in a late cue window;
secondary endpoint is post-cue completion after a guard interval. Reset all fast
state between training presentations and before each retrieval, retaining only
weights. Add no-recurrence and cue-offset recurrence-cut controls.

**Reasoning:** resets exclude carry-over from training. The guard reduces direct
residual effects; recurrence cuts test their causal contribution. A late response
does not prove a stable attractor; transient propagation is an admissible narrower
result. No Hopfield energy or convergence guarantee is asserted for this directed
spiking system. [Hopfield (1982)](https://pmc.ncbi.nlm.nih.gov/articles/PMC346238/)
is conceptual background, not a theorem about this implementation.

## 10. Decoding and falsification

**Proposal:** population activation above a threshold, reconstruction accuracy and
several control conditions.

**Assessment:** an arbitrary post-hoc threshold can manufacture success. Overall
accuracy is inflated by inactive negatives; cued features are trivial positives.
Top-k decoding forces output size using the answer structure. Disabling plasticity
only at retrieval is normal evaluation, not an untrained control. Shuffling trial
order preserves associations and is not a null for co-occurrence learning.

**Decision:** prespecify one rate threshold and windows, score uncued features
primarily, retain continuous score summaries, and report false positives, precision,
exact completion and activity. Include no-update exposure, margin-preserving
co-occurrence scrambling, shuffled learned E→E weights, recurrence cuts and empty
cues. Pair seeds and external inputs across conditions; treat seeds as independent
replicates. Define failure and instability before evaluation.

**Reasoning:** controls separate learning from exposure, specific associations from
increased gain, and recurrent effects from input. Threshold sensitivity is disclosed
without picking the most favorable threshold. Ground truth never enters dynamics
or learning; metrics are computed afterward. Parameter pilots cannot use final
evaluation seeds or be hidden in the reported result.

## 11. Observability, tests and milestones

**Proposal:** rasters, population activity, weight distributions/evolution; tests
spanning all milestones.

**Assessment:** plotting and experiment infrastructure are premature in M0. Emergent
behavior should not be a required unit-test outcome.

**Decision:** M0 contains analytical LIF tests and an optional voltage/raster example.
Add propagation/topology tests at M1 and isolated spike-pair tests at M2. M3 adds
population traces with cue/guard/readout windows and before/after E→E weight
histograms. Defer dashboards and weight animations. Keep M0–M5 with explicit gates.

**Reasoning:** mechanical correctness must precede interpretation. A correct
experiment may yield no memory. No M1 functionality is implemented in this task.

## Open questions

Can the planned sparse graph and fixed inhibition support selective recruitment?
Does Hebbian saturation erase useful contrast? Does pair STDP depress unordered
associations? How much does the imposed reset simplify the task? Do conclusions
survive timestep refinement, different input rates and overlapping codes? These
are research questions, not reasons to quietly tune against held-out answers.
