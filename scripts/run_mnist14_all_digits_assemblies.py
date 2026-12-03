"""Scale competitive hidden assemblies to all ten MNIST digits at 14×14.

The split and cue protocol match experiment 018, except that every MNIST digit
is included. A validation screen freezes the configuration before `--confirm`
uses the held-out test images.

    .venv/bin/python scripts/run_mnist14_all_digits_assemblies.py
    .venv/bin/python scripts/run_mnist14_all_digits_assemblies.py --confirm
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from snn.bcpnn_eval import completion_metrics, summarise
from snn.competitive_assembly import CompetitiveAssemblyParameters, fit, recall
from snn.mnist import binary_14x14, load

CLASSES = tuple(range(10))
TRAIN_PER_CLASS = 1000
VALIDATION_PER_CLASS = 200
TEST_PER_CLASS = 1000


@dataclass(frozen=True)
class Configuration:
    n_assemblies: int
    threshold: float


SCREEN = tuple(
    Configuration(count, threshold) for count in (128, 256, 512) for threshold in (0.3, 0.4, 0.5)
)
# Filled only after the validation screen, before the held-out confirmation run.
FROZEN = Configuration(n_assemblies=256, threshold=0.4)
# Best validation F1 for the information-score ablation; it does not meet the
# validation gate, so it is deliberately not confirmed on held-out test data.
FROZEN_INFORMATION = Configuration(n_assemblies=128, threshold=0.3)


def corrupt(activity: torch.Tensor, *, keep: float, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cues = []
    for row in activity:
        active = torch.nonzero(row).flatten()
        count = max(1, int(round(keep * active.numel())))
        cues.append(active[torch.randperm(active.numel(), generator=generator)[:count]])
    return cues


def split_training(
    images: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    train_indices = []
    validation_indices = []
    for label in CLASSES:
        indices = torch.nonzero(labels == label).flatten()
        train_indices.append(indices[:TRAIN_PER_CLASS])
        validation_indices.append(indices[TRAIN_PER_CLASS : TRAIN_PER_CLASS + VALIDATION_PER_CLASS])
    train_index = torch.cat(train_indices)
    validation_index = torch.cat(validation_indices)
    return (
        images[train_index],
        labels[train_index],
        images[validation_index],
        labels[validation_index],
    )


def score(
    configuration: Configuration,
    clean: torch.Tensor,
    labels: torch.Tensor,
    memory,
    class_prototypes: torch.Tensor,
    *,
    seed: int,
    selection: str,
) -> dict[str, float]:
    parameters = CompetitiveAssemblyParameters(
        n_assemblies=configuration.n_assemblies,
        presentations=50_000,
        output_threshold=configuration.threshold,
        selection=selection,
    )
    rows = []
    for cue, target, label in zip(corrupt(clean, keep=0.5, seed=seed), clean, labels, strict=True):
        predicted = set(recall(memory, cue, parameters=parameters).tolist())
        expected = set(torch.nonzero(target).flatten().tolist())
        row = completion_metrics(predicted, expected)
        predicted_indices = torch.tensor(sorted(predicted), dtype=torch.int64)
        predicted_class = int(torch.argmax(class_prototypes[:, predicted_indices].sum(dim=1)))
        row["class_ok"] = float(CLASSES[predicted_class] == int(label))
        rows.append(row)
    return summarise(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument(
        "--confirm", action="store_true", help="evaluate frozen setting on held-out test data"
    )
    parser.add_argument("--selection", choices=("overlap", "information"), default="overlap")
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
    frozen = FROZEN_INFORMATION if args.selection == "information" else FROZEN
    configurations = (frozen,) if args.confirm else SCREEN
    print(
        f"{'assemblies':>10} {'threshold':>9} {'f1':>6} {'precision':>10} "
        f"{'recall':>7} {'class':>7}"
    )
    for configuration in configurations:
        parameters = CompetitiveAssemblyParameters(
            n_assemblies=configuration.n_assemblies,
            presentations=50_000,
            output_threshold=configuration.threshold,
            selection=args.selection,
        )
        memory = fit(train_inputs, train_clean, parameters=parameters, seed=0)
        result = score(
            configuration,
            evaluation_clean,
            evaluation_labels,
            memory,
            class_prototypes,
            seed=2 if args.confirm else 1,
            selection=args.selection,
        )
        print(
            f"{configuration.n_assemblies:>10} {configuration.threshold:>9.1f} "
            f"{result['f1']:>6.3f} {result['precision']:>10.3f} "
            f"{result['recall']:>7.3f} {result['class_ok']:>7.3f}"
        )


if __name__ == "__main__":
    main()
