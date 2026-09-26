# Mathematical contract

Sections 1–5 describe implemented M0–M2 mechanics. Section 6 specifies the planned
M3 experiment; it is not a claim about memory or recall results.

## 1. Units and subthreshold dynamics (implemented)

Time is measured in milliseconds (ms), voltage in millivolts (mV). Input `drive_mv`
is u = R I, the membrane-resistance-scaled current, in mV. No resistance or
capacitance is separately identified and no ampere-valued input is accepted.

For each neuron outside refractoriness:

\[
\tau_m \frac{dv}{dt} = -(v-E_L)+u(t).
\]

M0 defaults are E_L = V_reset = −65 mV, threshold θ = −50 mV, τ_m = 20 ms,
Δt = 1 ms and absolute refractory duration 2 ms. Homogeneous parameters are an
engineering simplification, not a fitted cell model.

During [t_n, t_(n+1)), u_n is constant. Define α = exp(−Δt/τ_m). The trial voltage is

\[
\tilde v_{n+1}=E_L+u_n+(v_n-E_L-u_n)\alpha.
\]

The implementation evaluates the algebraically equivalent expression
v_n + (E_L − v_n + u_n)(1−α), using `expm1` for the last factor. This is exact
for the held input before threshold/reset, up to floating-point error. It is not
an exact solver for arbitrary time-dependent input or spike times. Negative drive
is permitted; there is no unmentioned lower voltage clamp.

This passive membrane abstraction and event/reset description follow the
[LIF treatment in Gerstner et al., *Neuronal Dynamics* (2014), §1.3](https://neuronaldynamics.epfl.ch/online/Ch1.S3.html).
Our endpoint event grid and API are explicit implementation choices.

## 2. Spikes, reset and refractoriness (implemented)

For a neuron eligible at t_n, s_(n+1) = 1 if trial voltage ≥ θ, otherwise 0.
The event time is t_(n+1), not t_n. A spike immediately replaces voltage by
V_reset and sets refractory counter K = t_ref / Δt. Parameters require an integer
K; non-grid durations are rejected rather than silently rounded.

A positive counter at the start of a step causes the entire step to be clamped at
V_reset, with no spike and no integrated drive. Decrement the counter by one.
For K = 2, a spike at 10 ms suppresses integration over [10,11) and [11,12).
Integration resumes over [12,13), so the earliest next endpoint event is 13 ms.
K = 0 resumes on the immediately following interval. There is at most one spike
per neuron per step; the grid rate ceiling is 1000 / ((K+1)Δt) Hz.

Action-potential waveforms and conductance-based refractory currents are omitted.
The clamp discards current during refractoriness; future synaptic filter state
may still evolve. State passed to `step` must be below threshold, with clamped
neurons at reset and valid counters. Non-finite inputs and overflow are errors.

## 3. Independent verification and numerical limits (implemented)

For zero drive, v(t)−E_L = (v(0)−E_L)exp(−t/τ_m). With a subthreshold constant
drive u, equilibrium is E_L+u. At threshold equality the cell fires.
For u > θ−E_L, the continuous time from reset to threshold is

\[
t_* = \tau_m\log\frac{E_L+u-V_{reset}}{E_L+u-\theta}.
\]

The first grid event from reset must lie in [t_*, t_*+Δt), apart from equality
roundoff at a grid boundary. The grid interspike interval at constant drive is
(K + ceil(t_*/Δt))Δt. Tests compare against these analytical predictions, exact
rest, refractory release, batching equivalence and repeatability, not learned
behavior. Refining Δt reduces event-time quantization but does not guarantee
identical recurrent trajectories in a later nonlinear network.

Float64 is the CPU reference. No global default dtype or RNG seed is changed.
Autograd inputs are rejected and stepping runs under `torch.no_grad()`. Finite
precision can shift a near-threshold spike by a bin; exact bitwise agreement
across machines, versions or dtypes is not promised.

## 4. Synaptic propagation (implemented M1)

For edge e from j to i, w_e is an instantaneous increment of a decaying
resistance-scaled synaptic drive, in mV. Positive/negative signs mean excitatory/
inhibitory current contributions; they do not model reversal potentials.
All edges have physical delay d = 1 ms and synaptic time constant τ_s = 5 ms.

Let s_i^n denote a spike at t_n and D = d/Δt be an integer. At boundary t_n,
a_j^n = s_j^(n−D) arrives (missing history is zero). Using weights before the
boundary's plasticity update:

\[
y_i^n = e^{-\Delta t/\tau_s}y_i^{n-1}
          + \sum_{e:\,target(e)=i}w_e\,a_{source(e)}^n.
\]

Hold u_i = y_i^n + u_ext,i^n during [t_n,t_(n+1)) and call the M0 membrane step.
Thus a spike at 10 ms arrives at 11 ms and can first affect an endpoint event
at 12 ms with the default grid. New spikes cannot recursively propagate within
the same interval. Filter decay is exact at boundaries but holding its value for
the membrane interval is a splitting approximation. Δt refinement must keep the
1 ms physical delay and stimulus event times fixed, and test changes in metrics.

This defines a discrete model, not an exact continuous synaptic convolution.
M1 has fixed weights and no weight bounds because it does not update weights;
the E→E bounds documented below begin with M2. Inhibition does not prove dynamic
stability. M1 tests cover delayed delivery, decay, summation, inhibition, graph
invariants and timestep refinement; they do not establish interesting network
dynamics or biological realism.

## 5. Local plasticity (implemented M2)

Only existing E→E edges are plastic. Presynaptic timing is **arrival time at the
synapse**, not source emission time. A shared trace per source is sufficient
because all delays are equal. Let x_j track pre-arrivals and z_i track postsynaptic
spikes. At each boundary first decay traces:

\[
\bar x_j=x_j e^{-\Delta t/\tau_x},\qquad
\bar z_i=z_i e^{-\Delta t/\tau_z}.
\]

With current arrival a_j and postsynaptic spike s_i at that same boundary:

| Rule | Weight increment before projection |
| --- | --- |
| Fixed | 0 |
| Symmetric Hebbian | η_H (s_i x̄_j + a_j z̄_i) |
| Pair STDP | η_+ s_i x̄_j − η_- a_j z̄_i |

Project updated E→E weights to [0,w_max], then set x_j = x̄_j+a_j and
z_i = z̄_i+s_i. Traces are dimensionless sums of past spikes; η values are mV
per weighted pair. There is no extra Δt multiplier on event updates. Both rules
use all earlier pairs, and exclude a pair with exactly equal arrival/post times.
The symmetric rule is timing-symmetric at a synapse, not a promise of symmetric
network weights or reciprocal topology.

Reference settings: τ_x = τ_z = 20 ms, η_H = η_+ = 0.01 mV, η_- = 0.0105 mV,
w_max = 8 mV. These are declared starting parameters, not evidence of optimality.
Slightly depression-dominated STDP has no positive independent-rate drift in the
usual low-rate approximation η_+τ_x−η_-τ_z < 0; correlations can change its sign.
Pure bounded Hebbian potentiation has no forgetting rule and can saturate.
Compare realized update magnitudes; this is not an optimized contest between rules.

The trace models follow the class of rules discussed in
[Gerstner et al., §19.2](https://neuronaldynamics.epfl.ch/online/Ch19.S2.html).
The chosen symmetric kernel, bounds, zero-lag exclusion and rates are our
engineering choices. [Bi & Poo (1998)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6793365/)
provide experimental evidence for timing-dependent changes in a specific cultured
preparation; that does not validate our entire model. Rate and cooperativity also
matter experimentally ([Sjöström, Turrigiano & Nelson, 2001](https://plasticity.muhc.mcgill.ca/DataPage/PDFs/Sjostrom_Neuron_2001.pdf)).

Experiment 004 adds an exploratory covariance rule. In addition to the fast
traces, each neuron holds a slow local event-rate estimate \(r\), updated as
an exponential moving average of only that neuron's own arrivals or spikes.
For a time constant \(\tau_r\), \(r\) moves toward 1 on an event and toward 0
otherwise. It persists across training presentations, while fast pair traces are
reset. The rule subtracts the expected fast trace, \(r\tau/\Delta t\), from
the observed fast trace before an event-driven update. Thus it rewards pairs
whose recent coactivity exceeds their endpoint-local usual level, and depresses
pairs below it. This is a deliberately simplified covariance approximation, not
a literal description of a neuron's biochemical state.

Local means a rule sees the synapse's weight and activity available at its two
endpoints, not an answer, loss or population reconstruction score. Trace and
weight clipping require no optimizer. Training phase boundaries are externally
scheduled; they are not outcome-dependent reward signals. `learning_enabled=False`
freezes weights and all plasticity state exactly; `reset_traces` preserves weights
and slow rate estimates while clearing fast traces for a new presentation.

## 6. What would count as memory? (planned M3)

Pattern completion is selective activity of withheld feature populations in
response to a partial input, measured against both absent-feature responses and
matched controls. It does not require indefinite activity. Persistent storage here
means the trained weights improve retrieval after every other state variable has
been reset. Without weight decay this is an imposed retention mechanism, not an
experiment establishing consolidation or real-time long-term stability.

Classical associative memory motivates this experiment
([Hopfield, 1982](https://pmc.ncbi.nlm.nih.gov/articles/PMC346238/)). Its energy-based
convergence argument cannot simply be transferred to delayed, directed E/I spiking
networks with these plasticity rules. We will measure time courses and post-cue
selectivity, not assume an attractor or define success as any recurrent firing.

Biological inspiration: spikes, leak, inhibition and activity-dependent synapses.
Theoretical abstractions: point LIF units, sparse graph and pair kernels.
Engineering simplifications: imposed feature populations, common parameters,
discrete event grid, hard bounds, fixed trial resets and externally chosen phases.
None of these distinctions should disappear in interpreting a positive result.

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
