# Local learning review — 27 September 2026

This is a targeted primary-source review, not an exhaustive survey. The goal is
to choose a reproducible baseline and an honest path to spike-driven learning.

## Relevant evidence

- **SoftHebb / Hebbian Deep Learning Without Feedback (ICLR 2023).**
  Competitive Hebbian representations can scale beyond toy associative patterns.
  The reported deep image results include a linear classifier, so representation
  learning and label learning must be identified separately. Source and authors'
  implementation: https://github.com/NeuromorphicComputing/SoftHebb and
  https://arxiv.org/abs/2209.11883.
- **Self-Contrastive Forward-Forward (Nature Communications, 1 July 2025).**
  Positive/negative examples provide a local learning objective for each layer.
  This is a promising route to deeper discriminative representations; locality
  does not automatically remove normalization, negative-sample, or readout costs.
  https://www.nature.com/articles/s41467-025-61037-0.
- **Backpropagation-free SNNs with Forward–Forward (Scientific Reports,
  20 March 2026; record updated 6 May 2026).** A concrete recent SNN direction,
  with a 2025 preprint and public implementation. Layer-local objectives offer a
  better specified next experiment than repeated arbitrary pixel heuristics.
  https://www.nature.com/articles/s41598-026-41671-4 and
  https://arxiv.org/abs/2502.20411. This project's experiment 024 does not
  reproduce that method or inherit its reported results.
- **Sparse Quantized Hopfield Network (Nature Communications, 2024).**
  Local online continual memory is a distinct useful target, with retrieval and
  retention questions beyond classification. Keep this branch if associative
  memory is the objective. https://www.nature.com/articles/s41467-024-46976-4.

## Choice implemented here

First establish whether competitive representations can support a usable local
classifier when labels are learned directly. Experiment 024 combines spherical
Hebbian centroids, sparse graded competitive activity, and an output-local delta
rule. It is a modest competitive-learning baseline inspired by the literature's
separation of representation and readout, **not a SoftHebb or FF reproduction**.

The encoder update uses presynaptic input, winner activity, and its own weight.
The readout update uses presynaptic feature activity and a teacher-minus-output
signal available at that output neuron. The latter is a local gradient of squared
error; calling the whole method gradient-free would be incorrect. Normalization
and top-k competition require population communication. Training uses mini-batch
averages, not an asynchronous synapse simulator.

## What would justify an SNN successor

1. Preserve a published rate baseline, dataset splits, seeds, and controls.
2. Implement actual input spikes, synaptic traces, and spike-triggered plasticity;
   replace centralized top-k/normalization with a measured E/I circuit.
3. Compare rate and spiking variants at equal data exposure, representation size,
   and teacher access. Measure accuracy, latency, spikes and synaptic events.
4. Require the spike-trained model to stay within two percentage points of this
   rate baseline across both MNIST and Fashion-MNIST before deeper architecture
   experiments. Add an event dataset to test temporal learning after that.
5. For depth, reproduce one published FF-SNN or SCFF method, including its
   negative-example construction and local loss, before inventing new rules.

Fixed layers, backpropagation, and softmax are separate choices. Experiment 024
has a fixed architecture, avoids hidden-layer error backpropagation, and uses
argmax rather than a softmax output. It demonstrates neither adaptive topology
nor a general replacement for deep backpropagation. An IF rate conversion is a
numerical bridge only, not evidence of neuromorphic efficiency or spike learning.
