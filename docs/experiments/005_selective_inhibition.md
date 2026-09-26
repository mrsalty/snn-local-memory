# Experiment 005 — local selective inhibition

Status: **development experiment; no outcome claimed yet**.

## Question

Can a local inhibitory circuit stop the current network from either falling
silent or activating many unrelated features, while still allowing the correct
missing features to be recruited from a two-feature cue?

The preceding positive-only, covariance, and scaling pilots did not produce
selective recall. The oracle probe showed that the fixed graph can complete a
pattern during the cue when it is given appropriate E→E weights. This experiment
adds a local way for interneurons to represent *which E cells they should spare*
and which competitors they should continue to inhibit.

## Mechanism under test

Only existing synapses change; no edge is added and the update never reads a
feature identity, pattern label, reconstruction score, error, or network-wide
activity value. On an existing synapse, the rule reads only delayed presynaptic
arrivals and postsynaptic spikes/traces.

During a co-active E/I event:

```text
E cell ── stronger E→I ──> interneuron ── weaker I→E ──> same E assembly
```

- E→E contacts strengthen, as in the original symmetric Hebbian arm. They are
  the route by which a cue can recruit withheld features.
- Co-active E→I contacts strengthen. An interneuron therefore becomes easier
  to recruit from an assembly it has seen before.
- Co-active I→E contacts become *less negative*. The recruited interneuron
  learns to spare the E cells that were active with it.
- I→E contacts onto inactive E cells remain at their original negative strength.
  When that interneuron is recruited at recall, it has a relatively stronger
  suppressive effect on competing E cells than on its associated assembly.

The rule uses the same symmetric trace product for all three changes. The
E→E/E→I update sizes and I→E release-from-inhibition update size are configured
separately. E→E weights are bounded at 0–8 mV, E→I weights at 0–16 mV, and
plastic I→E weights at −8 to −0.5 mV, so an inhibitory neuron cannot turn
excitatory.

This is a deliberately small local-circuit adaptation inspired by selective
inhibition models, not a reproduction of Kim & Kim's full DG–CA3–CA1 model.
In particular, their model contains structured hippocampal populations and
encoding/retrieval phases that this experiment does not yet implement.

## Required comparisons

The exploratory arm is trained on the same full-pattern presentations as the
reference experiment and evaluated on the same paired two-feature cues:

1. `selective_inhibition`: the local E→E, E→I, and I→E updates above.
2. `selective_inhibition_scrambled`: identical rule and marginal feature counts,
   but with the training co-occurrences checkerboard-scrambled each epoch.
3. `selective_inhibition_shuffled_weights`: after learning, shuffle all learned
   E→E, E→I, and I→E values within each target and source class. This preserves
   target-wise weight distributions while destroying their learned placement.
4. `selective_inhibition_no_recurrence`: remove every recurrent arrival during
   recall.
5. `selective_inhibition_recurrence_cut`: remove recurrence after cue offset.

The pre-existing no-update, E→E-Hebbian, STDP, scrambled, shuffled-weight, and
no-recurrence arms remain in the same run. Retrieval freezes all plastic state.

## Development protocol

The unmodified reference circuit produced zero inhibitory spikes in the initial
one-epoch smoke run. A rule cannot learn at E→I or I→E contacts without an
interneuron spike, so this is a circuit-operating-point failure, not a recall
result. The planned operating-point screen varies the *initial fixed* E→I
weight only, using 4, 6, and 8 mV. It selects a value with nonzero training I
activity and without global E bursts. It does not use reconstruction scores for
selection. The initial corrected mechanics pass below uses 8 mV only; it does
not complete that screen.

For example, this mechanics run uses 8 mV, one epoch, one retrieval realization,
and seed 0:

```sh
.venv/bin/python -m snn.experiment --seed 0 --smoke \
  --selective-inhibition-learning --ei-weight-mv 8 \
  --output outputs/experiment-005-smoke
```

The first full seed-0 pilot at 8 mV did make I cells fire and changed I→E
weights, but it had accidentally set E→I's initial value equal to its upper
bound, leaving no room for E→I association learning. It is retained as a
mechanics observation, not interpreted as a test of the complete circuit. The
corrected E→I upper bound is 16 mV.

## Initial development evidence

The corrected five-epoch seed-0 pilot at initial E→I = 8 mV and one retrieval
realization per cue confirms that both directions of the local circuit learn:

| arm | mean E→I weight | mean I→E weight | training I rate | primary recovery | primary FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| selective inhibition | 8.624 mV | −3.502 mV | 11.20 Hz | 0 | 0 |
| schedule-scrambled control | 8.616 mV | −3.510 mV | 11.04 Hz | 0 | 0 |

The E→I increase and the less-negative I→E value are the intended local
mechanics. However, retrieval remains silent at the fixed 5 Hz feature
threshold, and the scrambled control changes by nearly the same amount. Thus
this is **not selective competition or associative completion** yet. It is a
valid mechanics result only; do not promote it to fresh seeds or treat it as a
candidate parameter setting.

Once the operating point is fixed, the first full development point uses seed 0,
the original 20 epochs, one retrieval realization, and update sizes 0.01 mV for
E→E, E→I, and I→E release:

```sh
.venv/bin/python -m snn.experiment --seed 0 \
  --selective-inhibition-learning --ei-weight-mv <frozen-value> \
  --retrieval-trials 1 \
  --output outputs/experiment-005-pilot
```

Only after a documented development screen may one setting be frozen and tested
on fresh confirmation seeds. Seeds 100–119 remain unavailable because previous
experiments used them. Do not call a reduced false-positive rate a success if
missing-feature recovery also falls to zero.

## Interpretation

This experiment can distinguish three useful outcomes:

- **Useful selective competition:** recovery improves or holds while false
  positives and global activation fall; shuffled/scrambled controls fail to
  match it.
- **Broad gain control only:** firing falls, but recovery also vanishes. The
  circuit stabilizes activity without storing selective inhibitory structure.
- **No effective inhibitory recruitment:** E→I weights or inhibitory firing do
  not change enough; the mechanism is too weak in this topology or drive
  regime.

The result will not establish that real inhibitory cells use this exact rule.
It tests whether this local circuit motif is sufficient in the current model.

## References

- Kim, G. & Kim, P. (2025). [Selective inhibition in CA3: A mechanism for
  stable pattern completion through heterosynaptic
  plasticity](https://doi.org/10.1371/journal.pcbi.1013267). *PLOS
  Computational Biology*, 21, e1013267.
- Vogels, T. P., Sprekeler, H., Zenke, F., Clopath, C. & Gerstner, W. (2011).
  [Inhibitory plasticity balances excitation and inhibition in sensory pathways
  and memory networks](https://doi.org/10.1126/science.1211095). *Science*,
  334, 1569–1573.
