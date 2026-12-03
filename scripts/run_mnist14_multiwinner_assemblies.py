"""Screen sparse multi-winner recall on the fixed all-digit MNIST-14 protocol.

Learning remains the frozen 256-assembly, raw-overlap setup from experiment 019.
Only recall changes: the top few assemblies are softmax-normalized locally and
their clean-output prototypes are combined before thresholding.

    .venv/bin/python scripts/run_mnist14_multiwinner_assemblies.py
    .venv/bin/python scripts/run_mnist14_multiwinner_assemblies.py --confirm
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from run_mnist14_all_digits_assemblies import (
    CLASSES,
    TEST_PER_CLASS,
    corrupt,
    split_training,
)

from snn.bcpnn_eval import completion_metrics, summarise
from snn.competitive_assembly import CompetitiveAssemblyParameters, fit, recall
from snn.mnist import binary_14x14, load


@dataclass(frozen=True)
class Configuration:
    winners: int
    threshold: float


SCREEN = tuple(
    Configuration(winners, threshold) for winners in (1, 2, 4, 8) for threshold in (0.3, 0.4, 0.5)
)
# Filled only after the validation screen, before the held-out confirmation run.
FROZEN = Configuration(winners=1, threshold=0.4)
LEARNING = CompetitiveAssemblyParameters(
    n_assemblies=256, presentations=50_000, output_threshold=0.4
)


def score(
    configuration: Configuration,
    clean: torch.Tensor,
    labels: torch.Tensor,
    memory,
    class_prototypes: torch.Tensor,
    *,
    seed: int,
) -> dict[str, float]:
    parameters = CompetitiveAssemblyParameters(
        n_assemblies=LEARNING.n_assemblies,
        presentations=LEARNING.presentations,
        output_threshold=configuration.threshold,
        recall_winners=configuration.winners,
    )
    rows = []
    for cue, target, label in zip(corrupt(clean, keep=0.5, seed=seed), clean, labels, strict=True):
        predicted = set(recall(memory, cue, parameters=parameters).tolist())
        expected = set(torch.nonzero(target).flatten().tolist())
        row = completion_metrics(predicted, expected)
        indices = torch.tensor(sorted(predicted), dtype=torch.int64)
        predicted_class = int(torch.argmax(class_prototypes[:, indices].sum(dim=1)))
        row["class_ok"] = float(CLASSES[predicted_class] == int(label))
        rows.append(row)
    return summarise(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument(
        "--confirm", action="store_true", help="evaluate frozen setting on held-out test data"
    )
    args = parser.parse_args()
    source_train_images, source_train_labels = load(args.data, train=True)
    source_test_images, source_test_labels = load(args.data, train=False)
    train_images, train_labels, validation_images, validation_labels = split_training(
        source_train_images, source_train_labels
    )
    test_indices = torch.cat(
        [torch.nonzero(source_test_labels == label).flatten()[:TEST_PER_CLASS] for label in CLASSES]
    )
    test_images, test_labels = source_test_images[test_indices], source_test_labels[test_indices]
    train_clean = binary_14x14(train_images)
    evaluation_clean = binary_14x14(test_images if args.confirm else validation_images)
    evaluation_labels = test_labels if args.confirm else validation_labels
    train_inputs = torch.zeros_like(train_clean)
    for index, cue in enumerate(corrupt(train_clean, keep=0.75, seed=0)):
        train_inputs[index, cue] = 1.0
    class_prototypes = torch.stack(
        [train_clean[train_labels == label].mean(dim=0) for label in CLASSES]
    )
    memory = fit(train_inputs, train_clean, parameters=LEARNING, seed=0)
    configurations = (FROZEN,) if args.confirm else SCREEN
    print(f"{'winners':>8} {'threshold':>9} {'f1':>6} {'precision':>10} {'recall':>7} {'class':>7}")
    for configuration in configurations:
        result = score(
            configuration,
            evaluation_clean,
            evaluation_labels,
            memory,
            class_prototypes,
            seed=2 if args.confirm else 1,
        )
        print(
            f"{configuration.winners:>8} {configuration.threshold:>9.1f} "
            f"{result['f1']:>6.3f} {result['precision']:>10.3f} "
            f"{result['recall']:>7.3f} {result['class_ok']:>7.3f}"
        )


if __name__ == "__main__":
    main()
