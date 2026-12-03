# Experiment 026 — event-competitive encoder

## Question

Can the experiment-025 competitive encoder be expressed as a spike-driven
feature population with inhibitory feedback and spike-driven readout inputs,
while staying within two percentage points of the frozen experiment-024 rate
baseline on MNIST and Fashion-MNIST?

## Method

Each grayscale input value is a Bernoulli spike probability. Input spikes drive
unit-norm input→feature synapses. Feature cells integrate current and emit a
spike when their voltage reaches a fixed threshold. Any feature spike activates
a shared inhibitory cell for the next update; that cell subtracts the same
inhibitory current from every feature cell. There is no top-k operation.

An input→feature weight changes only from the input sample and that feature's
own emitted spike rate. The supervised label readout receives feature spike
rates and uses an output-local delta rule. Labels and output error do not reach
the encoder. This is still not fully biologically realistic: shared inhibition,
batch updates, normalized weights and a teacher signal are algorithmic
conveniences that must remain explicit.

The screen crosses width {512, 1024} and the predeclared calibrated
threshold/inhibition pairs {(4.0, 1.0), (8.0, 2.0)} with eight steps on the
fixed experiment-024 training and validation split. These thresholds were chosen
by a deterministic, label-free 256-image calibration: a threshold of 1.0 fired
on 95.6% of feature-cell updates and cannot express competition, while 4.0 and
8.0 gave 15.4% and 5.0% mean feature firing respectively. It freezes the best
validation configuration. The frozen configuration is then tested with seeds
0–2 on MNIST and transferred unchanged to Fashion-MNIST.

```sh
.venv/bin/python scripts/run_event_competitive_classifier.py --output outputs/event-screen.json
.venv/bin/python scripts/run_event_competitive_classifier.py --freeze outputs/event-screen.json --output outputs/event-mnist-confirm.json
.venv/bin/python scripts/run_event_competitive_classifier.py --data data/fashion-mnist --freeze outputs/event-screen.json --output outputs/event-fashion-confirm.json
```

## Predeclared decision

The bridge succeeds only if mean test accuracy is no more than two percentage
points below experiment 024 on both datasets: 94.30% MNIST and 82.71%
Fashion-MNIST. The report must include input, feature and inhibitory spike
counts, synaptic event counts, and the fixed time-step count for every seed.
Those counts characterize this dense software reference; they do not constitute
an energy measurement or a claim of hardware efficiency.

## Result — negative screen

The initial screen was run on the fixed MNIST validation split. A threshold of
1.0 made 95.6% of feature-cell updates spike in label-free calibration and gave
0.100 validation accuracy for every width/inhibition cell. The calibrated screen
also gave **0.100 validation accuracy in all four cells**:

| Width | Threshold | Inhibition | Validation accuracy |
| ---: | ---: | ---: | ---: |
| 512 | 4.0 | 1.0 | 0.100 |
| 512 | 8.0 | 2.0 | 0.100 |
| 1,024 | 4.0 | 1.0 | 0.100 |
| 1,024 | 8.0 | 2.0 | 0.100 |

This fails the predeclared MNIST gate (94.30%), so no test-set or Fashion-MNIST
confirmation was run. At thresholds 4.0 and 8.0, feature spike counts remain
very high (about 22.9M/13.6M events respectively for width 512 across the
6,000-image validation set). In the present rule, broadly active feature cells
receive similar spike-weighted updates and cease to provide a discriminative
code. The result rejects this particular shared-inhibition/update combination;
it does not reject spike-based local representation learning generally.

The next E/I iteration must first demonstrate sparse, differentiated feature
use and a no-learning control on validation. It must not be selected from test
accuracy. The remaining programme gates can proceed independently as reference
and protocol work.
