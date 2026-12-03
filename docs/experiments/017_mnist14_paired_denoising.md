# Experiment 017 — fixed MNIST-14 paired denoising benchmark

Status: **scaled pilot; the paired decoder clears its own sparse-readout gate but
does not beat template or class-prototype baselines.**

## Goal and protocol

This is the first benchmark using real images rather than synthetic glyphs. It
uses canonical MNIST digit images pooled to 14×14 binary pixels. The learning
claim remains narrow: corrupted input images and their clean paired targets are
clamped during training, so this is local paired denoising rather than
unsupervised representation learning.

The protocol is fixed before the test run:

- digits: 0, 1, and 2;
- model: the frozen experiment-016 decoder (`n_hidden=128`, sparsity 0.03,
  threshold 0);
- train input: 75% of each clean image's active pixels retained;
- validation and test input: 50% retained;
- metrics: exact pixel set, precision, recall, F1, and class recovery from the
  predicted pixels;
- all baselines search or summarize only training images.

The **advance gate** for scale-up is predeclared as held-out reconstruction F1 at
least 0.05 above the existing sparse read-out and class recovery no worse than
that read-out. Passing this gate justifies a larger benchmark run; it does not
claim superiority over lookup or class-prototype methods.

```sh
.venv/bin/python scripts/run_bcpnn_mnist14.py --download
.venv/bin/python scripts/run_bcpnn_mnist14.py
.venv/bin/python scripts/run_bcpnn_mnist14.py --full
```

## Compact fixed subset

100 training, 50 validation, and 100 test images per digit:

| model | test F1 | precision | recall | class recovery |
| --- | ---: | ---: | ---: | ---: |
| pixel frequency | 0.587 | 0.580 | 0.644 | 0.333 |
| nearest training image | **0.755** | 0.665 | **0.904** | **0.537** |
| label-aware class prototype | 0.676 | 0.632 | 0.753 | **0.770** |
| sparse read-out | 0.440 | **0.665** | 0.363 | 0.383 |
| paired reconstruction | 0.533 | 0.431 | 0.790 | 0.497 |

The paired decoder clears the advance gate: F1 improves by 0.093 and class
recovery by 0.114 over the sparse read-out.

## Larger fixed subset

1,000 training, 200 validation, and 1,000 test images per digit:

| model | test F1 | precision | recall | class recovery |
| --- | ---: | ---: | ---: | ---: |
| pixel frequency | 0.622 | 0.640 | 0.655 | 0.336 |
| nearest training image | **0.728** | 0.619 | **0.933** | 0.461 |
| label-aware class prototype | 0.718 | **0.687** | 0.777 | **0.735** |
| sparse read-out | 0.423 | **0.727** | 0.324 | 0.355 |
| paired reconstruction | 0.635 | 0.630 | 0.695 | 0.363 |

The paired decoder's F1 gain over sparse read-out grows to 0.212, so the
predeclared gate holds at the larger scale. However, it remains well behind
nearest-image and class-prototype baselines. Its weak class recovery shows that
pixel denoising and recognizing the digit are still separate problems.

## Uniform decoder-competition ablation

The first selectivity mechanism was a single inhibitory output population driven
by mean decoder activity. It subtracts `gain × mean(output activity)` from every
output unit for four fixed-point updates. It is a gain-control ablation, not the
assembly-specific inhibition proposed in the literature.

With the MNIST-14 training set and validation split fixed, every nonzero gain
reduced F1 below the unmodified decoder:

| gain | F1 | precision | recall |
| ---: | ---: | ---: | ---: |
| **0.00** | **0.647** | 0.652 | **0.696** |
| 0.25 | 0.638 | 0.662 | 0.668 |
| 0.50 | 0.632 | 0.669 | 0.649 |
| 1.00 | 0.603 | 0.687 | 0.586 |
| 2.00 | 0.560 | **0.711** | 0.506 |

The expected trade occurs—stronger inhibition raises precision—but it removes
more true pixels than false pixels. The frozen gain is therefore 0.0, which
confirms on the held-out test split at F1 0.635, precision 0.630, and recall
0.695. Uniform inhibition does not meet the next-mechanism gate and is not
integrated into the paired decoder.

```sh
.venv/bin/python scripts/run_bcpnn_mnist14_competition.py
.venv/bin/python scripts/run_bcpnn_mnist14_competition.py --confirm
```

## Findings and next gate

The prototype is now tested on real held-out images under a fixed train/
validation/test protocol. It has a reproducible advantage over its own prior
read-out, but it does not establish an advantage over simple non-neural methods.

Uniform output inhibition failed, so the next mechanism must be structured:
learned hidden competition or assembly-specific inhibition that can suppress
competing digit features without uniformly reducing all pixels. Its predeclared
gate is test F1 at least 0.05 above the frozen paired decoder **and** class
recovery at least 0.05 above 0.363 on the larger subset. It must use the same
split, corruption, and baselines.

## Learned pixel-compatibility recurrence

The second selectivity mechanism learned a BCPNN joint trace for every pair of
clean output pixels. At recall its log-ratio weights were iterated for four
output steps: pixels that often co-occur can reinforce each other; pixels that
rarely co-occur can suppress each other. This is structured by learned pixel
relationships, though it is still not an assembly-specific inhibitory circuit.

It also fails the validation gate. Small gains increase recall and class recovery
slightly but reduce precision enough to lower F1:

| recurrence gain | F1 | precision | recall | class recovery |
| ---: | ---: | ---: | ---: | ---: |
| **0.00** | **0.647** | **0.652** | 0.696 | 0.348 |
| 0.01 | 0.644 | 0.641 | 0.707 | 0.352 |
| 0.02 | 0.644 | 0.628 | 0.722 | 0.377 |
| 0.05 | 0.620 | 0.579 | 0.725 | **0.382** |
| 0.10 | 0.563 | 0.477 | **0.743** | 0.360 |

The frozen recurrence gain remains 0.0 and confirms on test at the original F1
0.635 and class recovery 0.363. Output co-occurrence alone does not distinguish
the correct digit strongly enough; the next architecture change must learn a
separate hidden assembly or inhibitory population, rather than adding another
global or pixel-level feedback term.

```sh
.venv/bin/python scripts/run_bcpnn_mnist14_structured_competition.py
.venv/bin/python scripts/run_bcpnn_mnist14_structured_competition.py --confirm
```

## Limitations

- Three digit classes and 14×14 binarization are a scale-up pilot, not full
  ten-class MNIST.
- Decoder training uses clean target images.
- Exact image recovery is expected to be harsh for handwriting instances; F1 and
  class recovery are the decision metrics.
