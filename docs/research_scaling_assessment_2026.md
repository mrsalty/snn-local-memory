# Research scaling assessment — 27 September 2026

## Conclusion

This repository is a credible starting point for research on local learning,
spiking computation and continual associative memory. It is not evidence that
its present architecture will scale to beat current spiking-neural-network (SNN)
benchmarks, or become a general replacement for conventional networks trained
with backpropagation.

Experiments 024 and 025 are the relevant evidence. The rate competitive encoder
reaches 96.30% MNIST and 84.71% Fashion-MNIST, while the input-spike/trace bridge
reaches 96.24% and 84.03%. The latter improves on its no-learning control, so
local spike traces can support a useful competitive feature layer. It remains a
single-layer intermediate model: centralized top-k competition, analog feature
activity at the readout, batch aggregation and dense computation remain. The
same experiment-024 protocol's 512-unit backprop-trained MLP reaches 98.09% and
88.68%. These comparisons establish a gap, not a resource-matched leaderboard.

Leading vision SNNs use much deeper architectures and generally rely on direct
surrogate-gradient training, conversion, or integer-training approximations.
For example, Yao et al. report 86.2% ImageNet-1K top-1 for their 173M-parameter
spike-driven transformer. That paper is a useful reference point, not an
exhaustive or permanent declaration of the field's SOTA:
https://arxiv.org/abs/2411.16061.

The core unknown is deep credit assignment. Wider prototype banks and recurrence
do not themselves explain how early synapses learn distinctions that improve a
later task. The project should therefore test a mechanism at each scale gate
instead of treating increased size as progress.

## Four-gate programme

1. **Event-competitive SNN bridge (experiment 026).** Replace centralized
   top-k selection with feature spiking plus inhibitory feedback, train the
   feature encoder from its own emitted spikes, and train the label readout from
   feature spike rates. Freeze a validation configuration and test three seeds
   on MNIST and Fashion-MNIST. Report accuracy, input/feature/inhibitory spikes,
   synaptic events and time steps. The gate is within two percentage points of
   experiment 024 on both datasets. This is the active implementation.
2. **Published local-learning baseline reproduction.** Reproduce the public
   Forward–Forward SNN implementation from Ghader et al. with its prescribed
   positive/negative construction, data splits and metrics. Record the upstream
   revision, environment and all deviations. Do not call it gradient-free: the
   paper describes a gradient-based local objective. The gate is matching the
   authors' reported benchmark range before modifying the method.
3. **Depth and scaling study.** Compare one, two and three learned stages after
   gate 2 has a reproducible reference. Sweep width and data exposure under a
   fixed validation-selection budget. For every model, include an untrained or
   frozen-feature control and a matched backprop baseline. The gate is a
   repeatable improvement from depth rather than a single selected run.
4. **One concrete advantage.** Select a continual or temporal benchmark where
   the project can plausibly offer something useful: online class increments,
   retention under interference, few-shot adaptation, or event-stream latency.
   Predeclare the metric, compute budget and baseline. A competitive accuracy
   score alone is not evidence of an SNN advantage; show retention, adaptation,
   latency or measured resource use at comparable accuracy.

The near-term target is not broad superiority. It is a clear, reproducible
result at one gate that identifies a learning mechanism whose benefit survives
the next increase in task complexity.
