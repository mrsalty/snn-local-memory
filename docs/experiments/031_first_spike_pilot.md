# First-spike race exploratory pilot

## Question and status

Can spike-timing competition avoid the collapsed encoder in experiment 026?
This is an exploratory validation-only probe, not a held-out test confirmation
or a fully local SNN. Its first MNIST seed led to trying the timing readout;
the other MNIST seeds and Fashion runs use the same fixed configuration. They
are follow-up validation, not an untouched selection set.

## Method

Use the experiment-024 54,000/6,000 class-stratified training/validation split,
512 initial centroids sampled from training images and normalized to unit norm,
three epochs, batches of 128 and eight Bernoulli input-spike time steps.
Each feature integrates incoming spikes with threshold 4. On each training
sample, the feature with the earliest threshold crossing wins. To resolve
within-step coincidences, interpolate the crossing time from the previous
voltage and the current. Only the winner updates, moving at rate 0.2 toward
the normalized presynaptic trace (decay 0.8), averaged within the batch;
weights are renormalized after every batch. There is no encoder label input.

Inference compares two encodings on the **same learned or initial weights**:

1. The original experiment-026 shared-inhibition spike rates (threshold 4,
   inhibition 1), L2-normalized per example before the supervised local delta
   readout. Those rates use recurrent inhibition and repeated spikes.
2. Independently simulated first threshold-crossing times without inhibition;
   all features integrate input spikes in parallel, and a centralized top-16
   operator retains their earliest crossings. Each retained feature's activity
   is the difference between its interpolated crossing time and that of the
   17th, L2-normalized per sample. The supervised delta readout is identical.

The timing readout uses high-precision interpolated times, centralized ranking,
subtraction and normalization; it does not demonstrate a local inhibitory
circuit. Dense matrix multiplication is used throughout. Input, inhibitory and
synaptic event counts, latency and energy were **not measured**; the reported
fraction is nonzero readout features, not a hardware event or energy metric.
Comparing the two encodings changes both the inhibitory dynamics and the
readout, so their difference is not an isolated timing ablation.

Labels are used to construct the stratified split and train the readout, not to
learn centroids. Learned and frozen arms use identical sampled initialization
and identical independently seeded input-spike streams for train and validation
(seed + 10 and seed + 20); readout shuffling uses the model seed. The official
test images were not loaded. All runs used CPU float32, four Torch threads,
Python 3.12.14 and PyTorch 2.14.0.

## Results

Full validation accuracy, seeds 0, 1, 2 in order:

| Dataset | Timing, trained | Timing, frozen | Dense rates, trained | Dense rates, frozen |
| --- | --- | --- | --- | --- |
| MNIST | 95.92%, 95.73%, 95.78% | 93.97%, 93.73%, 93.67% | 85.28%, 85.10%, 85.30% | 87.53%, 87.08%, 87.42% |
| Fashion-MNIST | 80.15%, 79.72%, 80.25% | 80.57%, 81.40%, 81.23% | 51.35%, 51.17%, 49.15% | 55.47%, 52.90%, 50.68% |

Every unit won at least one of the 162,000 training presentations per run;
none of those presentations was silent. Timing features were 3.125% nonzero
(16 of 512), a consequence of explicit top-16 selection. Raw dense-rate
activity was roughly 97–99% nonzero, and its readout inputs were normalized.

Timing plus race learning is encouraging on MNIST: it improves on the matched
untrained features by about two points and avoids the chance-level collapse.
On Fashion, learned features consistently trail the frozen control. Therefore
the hypothesis that this learning mechanism transfers to both datasets is not
supported, and it has not met experiment 026's two-dataset goal. The models are
not directly matched to experiment 024's 1,024-feature benchmark, and validation
accuracy must not be presented as a test-set comparison.

## Reproduction

For each dataset and seed, run, for example:

```sh
.venv/bin/python scripts/probe_first_spike_learning.py --seed 0 --data data/mnist --output /private/tmp/first-spike-mnist-0.json
.venv/bin/python scripts/probe_first_spike_learning.py --seed 0 --data data/fashion-mnist --output /private/tmp/first-spike-fashion-0.json
```

Change `--seed` to 1 or 2. Raw outputs are in `results/first_spike_probe_*`.
The probe script SHA256 is `097877daf2d9783a19177ff326bdb4706a1f1f85d09040f65d0ff7f700348c94`;
the imported spike module SHA256 is `1a549cd5b8ed57912b2af0f940a0c8e2478d693816b7275f40f992a17dd0fe97`.
MNIST train images/labels SHA256 are `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609`
and `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c`;
Fashion train images/labels are `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84`
and `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845`.

Potential follow-ups are to diagnose which Fashion classes and units lose
separability with training, test learning-rate or adaptive-threshold mechanisms
under a newly declared validation protocol, and separately replace centralized
ranking with an actual inhibitory circuit. Any new selection requires fresh
confirmation and explicit event counts before claims about competitive SNNs.
