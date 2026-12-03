"""Screen competitive hidden assemblies on the fixed MNIST-14 protocol.

Assemblies are learned from corrupted training inputs with local winner-only
prototype updates; their output prototypes learn paired clean targets. No digit
labels enter the model. The screen selects by validation F1.

    .venv/bin/python scripts/run_mnist14_competitive_assemblies.py
    .venv/bin/python scripts/run_mnist14_competitive_assemblies.py --confirm
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from snn.bcpnn_eval import completion_metrics, summarise
from snn.competitive_assembly import CompetitiveAssemblyParameters, fit, recall
from snn.mnist import binary_14x14, load

CLASSES = (0, 1, 2)


@dataclass(frozen=True)
class Configuration:
    n_assemblies: int
    threshold: float


SCREEN = tuple(
    Configuration(count, threshold) for count in (16, 32, 64) for threshold in (0.4, 0.5, 0.6)
)
FROZEN = Configuration(n_assemblies=64, threshold=0.4)


def corrupt(activity: torch.Tensor, *, keep: float, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cues = []
    for row in activity:
        active = torch.nonzero(row).flatten()
        count = max(1, int(round(keep * active.numel())))
        cues.append(active[torch.randperm(active.numel(), generator=generator)[:count]])
    return cues


def train_validation(images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, ...]:
    train_indices = []
    validation_indices = []
    for label in CLASSES:
        indices = torch.nonzero(labels == label).flatten()
        train_indices.append(indices[:1000])
        validation_indices.append(indices[1000:1200])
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
    prototypes: torch.Tensor,
    seed: int,
) -> dict[str, float]:
    parameters = CompetitiveAssemblyParameters(
        n_assemblies=configuration.n_assemblies,
        output_threshold=configuration.threshold,
    )
    rows = []
    for cue, target, label in zip(corrupt(clean, keep=0.5, seed=seed), clean, labels, strict=True):
        predicted = set(recall(memory, cue, parameters=parameters).tolist())
        expected = set(torch.nonzero(target).flatten().tolist())
        row = completion_metrics(predicted, expected)
        predicted_indices = torch.tensor(sorted(predicted), dtype=torch.int64)
        predicted_class = int(torch.argmax(prototypes[:, predicted_indices].sum(dim=1)))
        row["class_ok"] = float(CLASSES[predicted_class] == int(label))
        rows.append(row)
    return summarise(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument(
        "--confirm", action="store_true", help="evaluate frozen configuration on test data"
    )
    args = parser.parse_args()
    train_images, train_labels = load(args.data, train=True)
    test_images, test_labels = load(args.data, train=False)
    train_images, train_labels, validation_images, validation_labels = train_validation(
        train_images, train_labels
    )
    test_index = torch.cat(
        [torch.nonzero(test_labels == label).flatten()[:1000] for label in CLASSES]
    )
    test_images, test_labels = test_images[test_index], test_labels[test_index]
    train_clean = binary_14x14(train_images)
    evaluation_images = test_images if args.confirm else validation_images
    evaluation_clean = binary_14x14(evaluation_images)
    evaluation_labels = test_labels if args.confirm else validation_labels
    train_inputs = torch.zeros_like(train_clean)
    for index, cue in enumerate(corrupt(train_clean, keep=0.75, seed=0)):
        train_inputs[index, cue] = 1.0
    prototypes = torch.stack([train_clean[train_labels == label].mean(dim=0) for label in CLASSES])
    configurations = (FROZEN,) if args.confirm else SCREEN
    print(
        f"{'assemblies':>10} {'threshold':>9} {'f1':>6} {'precision':>10} "
        f"{'recall':>7} {'class':>7}"
    )
    for configuration in configurations:
        parameters = CompetitiveAssemblyParameters(
            n_assemblies=configuration.n_assemblies,
            output_threshold=configuration.threshold,
        )
        memory = fit(train_inputs, train_clean, parameters=parameters, seed=0)
        result = score(
            configuration,
            evaluation_clean,
            evaluation_labels,
            memory,
            prototypes,
            2 if args.confirm else 1,
        )
        print(
            f"{configuration.n_assemblies:>10} {configuration.threshold:>9.1f} "
            f"{result['f1']:>6.3f} "
            f"{result['precision']:>10.3f} {result['recall']:>7.3f} {result['class_ok']:>7.3f}"
        )


if __name__ == "__main__":
    main()
