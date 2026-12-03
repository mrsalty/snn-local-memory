"""Screen uniform decoder competition on the fixed MNIST-14 protocol.

Competition is a single inhibitory output pool driven by mean decoder activity.
It is tested as a gain-control ablation; it is not assembly-specific inhibition.

    .venv/bin/python scripts/run_bcpnn_mnist14_competition.py
    .venv/bin/python scripts/run_bcpnn_mnist14_competition.py --confirm
"""

import argparse
from pathlib import Path

import torch

from snn.bcpnn_eval import completion_metrics, summarise
from snn.bcpnn_reconstruction import fit_paired, recall_paired
from snn.bcpnn_sparse import BCPNNSparseParameters
from snn.mnist import binary_14x14, load

PARAMETERS = BCPNNSparseParameters(
    n_features=196, n_hidden=128, sparsity=0.03, readout_mode="threshold", readout_threshold=0.0
)
GAINS = (0.0, 0.25, 0.5, 1.0, 2.0)
FROZEN_GAIN = 0.0
CLASSES = (0, 1, 2)


def corrupt(activity: torch.Tensor, *, keep: float, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cues = []
    for row in activity:
        active = torch.nonzero(row).flatten()
        count = max(1, int(round(keep * active.numel())))
        cues.append(active[torch.randperm(active.numel(), generator=generator)[:count]])
    return cues


def train_validation_split(
    images: torch.Tensor, labels: torch.Tensor, train_per_class: int, validation_per_class: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    train_indices = []
    validation_indices = []
    for label in CLASSES:
        indices = torch.nonzero(labels == label).flatten()
        train_indices.append(indices[:train_per_class])
        validation_indices.append(indices[train_per_class : train_per_class + validation_per_class])
    train_index = torch.cat(train_indices)
    validation_index = torch.cat(validation_indices)
    return (
        images[train_index],
        labels[train_index],
        images[validation_index],
        labels[validation_index],
    )


def evaluate(gain: float, clean: torch.Tensor, memory, *, seed: int) -> dict[str, float]:
    rows = []
    for cue, target in zip(corrupt(clean, keep=0.5, seed=seed), clean, strict=True):
        predicted = set(
            recall_paired(
                memory, cue, parameters=PARAMETERS, seed=seed, competition_gain=gain
            ).tolist()
        )
        expected = set(torch.nonzero(target).flatten().tolist())
        rows.append(completion_metrics(predicted, expected))
    return summarise(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--confirm", action="store_true", help="evaluate frozen gain on test data")
    args = parser.parse_args()
    train_images, train_labels = load(args.data, train=True)
    test_images, test_labels = load(args.data, train=False)
    train_images, train_labels, validation_images, _ = train_validation_split(
        train_images, train_labels, 1000, 200
    )
    test_indices = torch.cat(
        [torch.nonzero(test_labels == label).flatten()[:1000] for label in CLASSES]
    )
    test_images = test_images[test_indices]
    train_clean = binary_14x14(train_images)
    evaluation_clean = binary_14x14(test_images if args.confirm else validation_images)
    train_inputs = torch.zeros_like(train_clean)
    for index, cue in enumerate(corrupt(train_clean, keep=0.75, seed=0)):
        train_inputs[index, cue] = 1.0
    memory = fit_paired(train_inputs, train_clean, parameters=PARAMETERS, seed=0)
    gains = (FROZEN_GAIN,) if args.confirm else GAINS
    print(f"{'gain':>6} {'exact':>7} {'f1':>6} {'precision':>10} {'recall':>7}")
    for gain in gains:
        result = evaluate(gain, evaluation_clean, memory, seed=2 if args.confirm else 1)
        print(
            f"{gain:>6.2f} {result['exact']:>7.3f} {result['f1']:>6.3f} "
            f"{result['precision']:>10.3f} {result['recall']:>7.3f}"
        )


if __name__ == "__main__":
    main()
