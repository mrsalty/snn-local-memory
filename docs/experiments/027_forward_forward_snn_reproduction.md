# Experiment 027 — Forward–Forward SNN reproduction

## Purpose

Establish a published backpropagation-free SNN reference before proposing a new
deep local-learning rule. The target is Ghader et al., “Backpropagation-free
spiking neural networks with the forward–forward algorithm,” *Scientific
Reports* (2026), and its public implementation: https://github.com/mngh-cs/SNN_FF.
The source snapshot inspected for this experiment is commit
`409eaefc7bcca50b7ad95b609552441046ad9120`.

## Reproduction contract

1. Pin the upstream commit, Python/PyTorch versions, dataset source and the
   authors' invoked configuration in a local manifest.
2. Run the unmodified upstream MNIST, Fashion-MNIST and at least one temporal
   benchmark covered by the paper, using its prescribed positive/negative sample
   construction.
3. Repeat the reported seed protocol or report why it is unavailable. Preserve
   command output, metric definitions, model size, time steps and hardware.
4. Only after the upstream result is matched within a stated tolerance may a
   local variant be made. Each difference must have an ablation against the
   pinned baseline.

The pinned `FF_SNN/SNNFF_MNIST.py` and `SNNFF_FMNIST.py` set PyTorch seed 42,
download their torchvision datasets and set `num_epochs = 1 + 300`. The source
also provides N-MNIST and SHD scripts, the latter setting `num_epochs = 1 +
600`. The upstream repository has no dependency lockfile; its scripts import
`snntorch`, `torchvision`, and, for temporal datasets, `tonic`. The reproduction
environment must therefore pin compatible versions before the run.

## Execution record

The source was cloned into an isolated temporary checkout at the pinned commit.
The project environment was extended with `snntorch==1.0.0`,
`torchvision==0.29.0`, and `pandas==3.0.6`; it already had `torch==2.14.0`.
The unmodified MNIST SNN script downloaded and preprocessed MNIST, then began
its prescribed 301-epoch CPU run. It remains incomplete at the time of this
record, so there is no reproduced accuracy and no comparison claim. The next
action is to collect its generated `test_acc.txt` only after the process exits
successfully; do not substitute a shortened epoch run for this reproduction.

The method uses layer-local objectives but the paper describes them as
gradient-based. This experiment will not label it gradient-free or claim that
it validates the present repository's learning rules.

## Gate

Match the authors' reported range under a documented equivalent setup. Failure
to reproduce is an outcome requiring diagnosis before architectural changes.
