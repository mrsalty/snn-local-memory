# Literature options for spiking associative memory

This note records published approaches that may help with the project's
selective pattern-completion problem. It compares different models, not a ranking
on one shared benchmark. A paper that demonstrates stable synaptic weights has
not necessarily demonstrated useful recall; a paper that demonstrates recall
may rely on a different architecture, representation, or training setup.

## Our question

The current experiment supplies fixed feature representations, trains recurrent
E→E weights from full patterns using local activity, and tests whether partial
cues recover missing features without activating unrelated features. The oracle
probe showed that the existing graph can support selective cue-time completion
with hand-assigned weights, though the strongest useful setting was not stable
for every cue. The covariance-rule pilot did not find a selective learning-rate
setting.

The literature therefore offers two distinct next questions:

1. Can an established full memory architecture perform this kind of recall?
2. Can a local weight update, inserted into our current graph, learn useful
   weights?

These should be separate investigations because changing the architecture and
the learning rule together would obscure what caused a result.

## Approaches

| Approach | What it demonstrates | Main ingredients | Fit to this project |
| --- | --- | --- | --- |
| **BCPNN spiking associative memory** — Ravichandran, Lansner & Herman (2024) | Tests completion of partly occluded MNIST images and reports recurrently driven cleanup after the cue ends. It also compares rate, spiking, and sparse-spiking versions. | Modular input/hidden/reconstruction populations; local competition within modules; Bayesian-Hebbian synaptic traces; activity-dependent structural rewiring; recurrent hidden connections. The spiking units use stochastic Poisson spike generation rather than LIF membrane dynamics. | Best published reference to reproduce for cue-removal completion. It is a whole architecture and representation-learning system, not a drop-in plasticity rule. Its recall can converge to a class prototype, unlike exact recovery of one of our eight patterns. Public code: [BCPNNSim-Frontiers2024](https://github.com/nbrav/BCPNNSim-Frontiers2024). |
| **Bayesian-Hebbian BCP / BOM benchmark** — Lansner *et al.* (2026 preprint) | In a direct comparison of seven local Hebbian rules for sparse recurrent associative memory, Bayesian-Hebbian BCP and BOMs have the highest capacity in almost all conditions. BCP capacity is about 3× additive Hebb and close to 2× the runner-up presynaptic-covariance rule. | Each endpoint retains a marginal activity estimate and each synapse retains a joint-activity estimate. The weight is a log-ratio: co-activity relative to the activity expected from independent endpoints. A modular soft winner-take-all circuit supplies competition. | This is the strongest currently found *rule-level* evidence against spending another main experiment on additive, simple covariance, or weight-dependent STDP alone. It strengthens the case for BCPNN, but its benchmark uses rate/binary units and allows negative effective couplings, which cannot be copied unchanged onto our positive-only E→E synapses. [Preprint PDF](https://borowiecki.dev/pdf/2605.01074). |
| **Competitive STDP** — Song, Miller & Abbott (2000) | Shows in a model how STDP can make inputs compete: inputs that reliably help trigger the postsynaptic cell gain strength, while less effective inputs weaken. | Timing-dependent LTP/LTD in recurrently driven synapses, with competition emerging through postsynaptic spike timing and the surrounding circuit. | Closest conceptual fit for a local update in our current graph. It does not directly demonstrate our fixed-pattern, cue-removal task. A reproduction should first match the paper's neuron/input protocol, then separately test the rule in our graph. [Paper DOI](https://doi.org/10.1038/78829); [author-hosted paper PDF](https://www.seti.net/Neuron%20Lab/NeuronReferences/Competitive%20Hebbian%20learning%20-%20Song%202000%20.pdf). |
| **Symmetric STDP in CA3** — Mishra *et al.* (2016) | A recurrent integrate-and-fire autoassociative network retrieves stored patterns from 50%-complete cues. Its symmetric rule greatly outperforms an asymmetric timing rule for static patterns in that model. | Any close pair of spikes strengthens a recurrent excitatory connection, independent of which cell spiked first; global inhibition controls total activity. This symmetry treats a static memory as an undirected association, rather than a sequence. | A better direct match than Song STDP for our static pattern task. However, its published rule is LTP-only and its 3,000-neuron model uses a different recall dynamic; our positive-only experiment already warns that this can saturate. It is a useful controlled test only after adding a specified bounded/depressing counterpart. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4869174/). |
| **Inhibitory-plasticity memory network** — Vogels *et al.* (2011) | In a recurrent spiking memory network, inhibitory plasticity restores balanced asynchronous activity and lets externally cued memory patterns reactivate. | Local inhibitory STDP adjusts inhibition toward a target postsynaptic rate, counteracting excess excitation. | The cleanest, well-established E/I stabilizer for the present LIF code. It directly addresses our silence-versus-global-activation jump, but is a gain-control mechanism, not by itself a pattern-specific learning rule. [Paper abstract](https://pubmed.ncbi.nlm.nih.gov/22075724/). |
| **Selective inhibition through E→I heterosynaptic plasticity** — Kim & Kim (2025) | A hippocampal spiking model learns inhibitory cells associated with particular assemblies. Those cells suppress competing assemblies, improving completion under weak cues, overlap, unequal memory size, and more competing memories. | Symmetric recurrent STDP plus plastic E→I connections; direct cue input; a full DG–CA3–CA1 architecture. | Most promising new *spiking circuit mechanism* for reducing false positives, and it comes with [public code](https://github.com/kgt1220/Hippocampus_SNN). It is not a drop-in rule: the published implementation has several hippocampal populations, Izhikevich neurons, and manually tuned dynamics. Treat it as a full reference reproduction, not a small patch to the current random graph. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12244581/). |
| **Weight-dependent STDP** — van Rossum, Bi & Turrigiano (2000) | Shows that making potentiation depend on starting synaptic strength can produce a stable, unimodal weight distribution under random stimulation. | Pair STDP with potentiation that is smaller for strong synapses and multiplicative depression; activity-dependent scaling is also studied as a separate mechanism. | Useful as a stabilizing rule and a direct answer to runaway additive updates. Weight stability alone does not guarantee pattern-specific associations or selective recall. Treat it as a control or a separately versioned ingredient. [Journal article](https://doi.org/10.1523/JNEUROSCI.20-23-08812.2000); [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773092/). |
| **Orchestrated plasticity** — Zenke, Agnes & Gerstner (2015) | Demonstrates formation and recall of cell assemblies in a recurrent spiking network, including selective delay activity. The paper reports that standard STDP alone destabilized activity in its model. | LIF network with short-term plasticity, triplet STDP, transmitter-dependent potentiation, heterosynaptic depression, consolidation, and inhibitory STDP. Several mechanisms act together on different timescales. | Strong precedent that stable assembly memory may need more than a single Hebbian update. It is substantially more complex than this project's current model, so reproduce it as a separate reference rather than importing several mechanisms at once. Public reproduction: [Auryn example and code links](https://zenkelab.org/auryn/doku.php?id=examples%3Aorchestrated_plasticity). [Paper](https://doi.org/10.1038/ncomms7922). |
| **Low-rank spiking associative memory** — Podlaski & Machens (PMLR 2026 workshop proceedings) | Reports stable, overlapping pattern storage, robust completion, and capacity that grows linearly with network size. | A geometric low-rank recurrent-network construction; activity lies on a low-dimensional manifold, and learning rules set the manifold's stored states. | Relevant as a recent performance-oriented design, but it is not a local synaptic-plasticity solution for the current random graph. The proceedings paper is a workshop contribution and should be treated as a research lead, not an established biological recipe. [Paper and PDF](https://proceedings.mlr.press/v282/podlaski26a.html). |

## What is and is not established

- The **van Rossum** result concerns stability of the weight distribution under
  its modeled stimulation. It does not show that this rule by itself gives
  selective associative recall.
- The **Song et al.** result is about competition among inputs through STDP and
  postsynaptic timing. It motivates a local-rule experiment, but its success
  does not transfer automatically to our topology, cue encoding, and evaluation.
- The **BCPNN** and **Zenke et al.** results include important architecture and
  circuit mechanisms beyond an isolated update equation.
- The recent **BCP/BOM benchmark** is unusually useful because it compares
  rules on shared tasks. It is still a preprint, uses rate/binary units rather
  than LIF spikes, and does not establish that an unmodified BCP rule works
  with the project's fixed signed E/I wiring.
- **Symmetric STDP** matches static association better than an asymmetric
  sequence-learning window, but the published success does not remove the need
  for depression or a weight bound in our much smaller network.
- **Inhibitory plasticity** and **selective inhibition** solve a different
  part of the problem from E→E learning: they make the assemblies compete and
  keep the network in a useful activity range. They are not a replacement for
  stored excitatory associations.
- The **Podlaski & Machens** result designs recurrent dynamics and connectivity
  around a low-rank geometric structure. It is not an apples-to-apples rule
  comparison with our sparse random E/I graph.
- These papers do not establish one state-of-the-art solution on a common
  benchmark matching our eight-pattern experiment. Describe them as published
  references or candidate approaches, not as "the SOTA rule."

## Recommendation after the broader review

Use **BCPNN as the primary next architecture**, not another minor variant of
the current E→E STDP rule. It best fits the actual desired behaviour—local
learning, partial-cue completion, and useful activity after the external cue—
and has both a spiking implementation with public code and the strongest
currently found comparative rule-level evidence. This recommendation is about
the likelihood of obtaining a meaningful result, not about claiming that BCPNN
is an established universal biological solution.

The cost is deliberate: BCPNN is a new reference architecture. Its local
traces include a persistent joint-activity value at each synapse and a marginal
activity value at each neuron; these are part of the learning machinery, not a
stored answer. Its negative *effective* associations need a competitive
inhibitory circuit, rather than illegal negative E→E weights. Therefore we
should reproduce it faithfully before adapting it to the eight-pattern task.

For a closer LIF/E-I follow-up, the most defensible option is **two mechanisms
with separate controls**: a bounded symmetric E→E STDP rule for the static
associations, plus Vogels-style inhibitory plasticity for E/I balance. This is
a research adaptation, not a published drop-in solution for our benchmark.
The newer selective-inhibition CA3 model is more promising still for false
positives, but its architectural jump is large enough that it should be a
separate reproduction track rather than the next change to our code.

Modern/dense Hopfield networks, low-rank designs, pseudoinverse rules, and
supervised eligibility-trace methods may obtain strong recall, but they change
the question: they require extra hidden populations, global/non-local training
information, designed low-rank connectivity, or an error/reward signal. They
are not better answers to the project's local-spiking-learning question.

## Recommended sequence

1. **Reproduce BCPNN as a separate reference.** Its public code and explicit
   partial-cue and post-input phases make it the clearest end-to-end comparison.
   First reproduce one published task; only then adapt the task to our eight
   patterns. The adapted task is a comparison, not an exact paper replication.
2. **Adapt BCPNN to the project benchmark, unchanged except for the pattern
   source and evaluation.** Freeze its own parameters first; then use our eight
   patterns and score cue-time completion and post-cue persistence against the
   same controls.
3. **If retaining the existing LIF graph is important, make a single explicit
   research adaptation:** bounded symmetric E→E STDP plus inhibitory STDP.
   Compare E→E-only, I-only, combined, no-update, schedule-scrambled, shuffled
   weights, and no recurrence. This separates association storage from gain
   control.
4. **Reproduce selective-inhibition CA3 only if BCPNN’s modular competition is
   the important winning ingredient or if the LIF adaptation remains
   non-selective.** Do not transplant pieces of its full hippocampal circuit
   without their control conditions.
5. **Keep low-rank designs, modern Hopfield models, and orchestrated plasticity
   as distinct architecture tracks.** They may be useful if the question shifts
   from local plasticity on a fixed sparse graph to what recurrent spiking
   dynamics can store and retrieve.

Exploratory parameter screens should use development seeds and preserve every
tried value. Confirmation requires a setting frozen in advance and a fresh seed
set; seeds 100–119 have already been used in experiments 001 and 002.

## References

- Ravichandran, N., Lansner, A. & Herman, P. (2024). [Spiking representation
  learning for associative memories](https://doi.org/10.3389/fnins.2024.1439414).
  *Frontiers in Neuroscience*, 18, 1439414.
- Lansner, A., Knoblauch, A., Ravichandran, N. B. & Herman, P. (2026 preprint).
  [Benchmarking local Hebbian learning rules for memory storage and prototype
  extraction](https://borowiecki.dev/pdf/2605.01074).
- Mishra, R. K., Kim, S., Guzman, S. J. & Jonas, P. (2016). [Symmetric
  spike-timing-dependent plasticity at CA3–CA3 synapses optimizes storage and
  recall in autoassociative networks](https://doi.org/10.1038/ncomms11552).
  *Nature Communications*, 7, 11552.
- Vogels, T. P., Sprekeler, H., Zenke, F., Clopath, C. & Gerstner, W. (2011).
  [Inhibitory plasticity balances excitation and inhibition in sensory pathways
  and memory networks](https://doi.org/10.1126/science.1211095). *Science*,
  334, 1569–1573.
- Kim, G. & Kim, P. (2025). [Selective inhibition in CA3: A mechanism for
  stable pattern completion through heterosynaptic
  plasticity](https://doi.org/10.1371/journal.pcbi.1013267). *PLOS
  Computational Biology*, 21, e1013267.
- Song, S., Miller, K. D. & Abbott, L. F. (2000). [Competitive Hebbian learning
  through spike-timing-dependent synaptic
  plasticity](https://doi.org/10.1038/78829). *Nature Neuroscience*, 3, 919–926.
- van Rossum, M. C. W., Bi, G. Q. & Turrigiano, G. G. (2000). [Stable Hebbian
  learning from spike timing-dependent synaptic
  plasticity](https://doi.org/10.1523/JNEUROSCI.20-23-08812.2000). *Journal of
  Neuroscience*, 20(23), 8812–8821.
- Zenke, F., Agnes, E. J. & Gerstner, W. (2015). [Diverse synaptic plasticity
  mechanisms orchestrated to form and retrieve memories in spiking neural
  networks](https://doi.org/10.1038/ncomms7922). *Nature Communications*, 6,
  6922.
- Podlaski, W. F. & Machens, C. K. (2026). [Storing overlapping associative
  memories on latent manifolds in low-rank spiking
  networks](https://proceedings.mlr.press/v282/podlaski26a.html). *Proceedings
  of Machine Learning Research*, 282, 1219–1235. NeurIPS Symmetry and Geometry
  workshop proceedings.
