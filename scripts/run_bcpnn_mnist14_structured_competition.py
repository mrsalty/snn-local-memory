"""Screen learned output co-occurrence recurrence on fixed MNIST-14.

Clean target pixels learn a local output-output BCPNN trace.  At recall, positive
co-occurrence reinforces compatible strokes and negative co-occurrence suppresses
incompatible pixels.  This is structured output competition, distinct from the
uniform inhibitory-pool ablation.

    .venv/bin/python scripts/run_bcpnn_mnist14_structured_competition.py
    .venv/bin/python scripts/run_bcpnn_mnist14_structured_competition.py --confirm
"""

import argparse
from pathlib import Path

import torch

from snn.bcpnn_eval import completion_metrics, summarise
from snn.bcpnn_reconstruction import fit_paired, recall_paired
from snn.bcpnn_sparse import BCPNNSparseParameters
from snn.mnist import binary_14x14, load

CLASSES = (0, 1, 2)
PARAMETERS = BCPNNSparseParameters(
    n_features=196, n_hidden=128, sparsity=0.03, readout_mode="threshold", readout_threshold=0.0
)
GAINS = (0.0, 0.01, 0.02, 0.05, 0.1)
FROZEN_GAIN = 0.0


def corrupt(activity: torch.Tensor, *, keep: float, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cues = []
    for row in activity:
        active = torch.nonzero(row).flatten()
        count = max(1, int(round(keep * active.numel())))
        cues.append(active[torch.randperm(active.numel(), generator=generator)[:count]])
    return cues


def split_train_validation(
    images: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    gain: float,
    clean: torch.Tensor,
    labels: torch.Tensor,
    train_clean: torch.Tensor,
    train_labels: torch.Tensor,
    memory,
    *,
    seed: int,
) -> dict[str, float]:
    rows = []
    prototypes = torch.stack([train_clean[train_labels == label].mean(dim=0) for label in CLASSES])
    for cue, target, label in zip(corrupt(clean, keep=0.5, seed=seed), clean, labels, strict=True):
        predicted = set(
            recall_paired(
                memory, cue, parameters=PARAMETERS, seed=seed, output_recurrence_gain=gain
            ).tolist()
        )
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
    parser.add_argument("--confirm", action="store_true", help="evaluate frozen gain on test data")
    args = parser.parse_args()
    train_images, train_labels = load(args.data, train=True)
    test_images, test_labels = load(args.data, train=False)
    train_images, train_labels, validation_images, validation_labels = split_train_validation(
        train_images, train_labels
    )
    test_indices = torch.cat(
        [torch.nonzero(test_labels == label).flatten()[:1000] for label in CLASSES]
    )
    test_images, test_labels = test_images[test_indices], test_labels[test_indices]
    train_clean = binary_14x14(train_images)
    evaluation_clean = binary_14x14(test_images if args.confirm else validation_images)
    evaluation_labels = test_labels if args.confirm else validation_labels
    train_inputs = torch.zeros_like(train_clean)
    for index, cue in enumerate(corrupt(train_clean, keep=0.75, seed=0)):
        train_inputs[index, cue] = 1.0
    memory = fit_paired(train_inputs, train_clean, parameters=PARAMETERS, seed=0)
    gains = (FROZEN_GAIN,) if args.confirm else GAINS
    print(f"{'gain':>6} {'f1':>6} {'precision':>10} {'recall':>7} {'class':>7}")
    for gain in gains:
        result = score(
            gain,
            evaluation_clean,
            evaluation_labels,
            train_clean,
            train_labels,
            memory,
            seed=2 if args.confirm else 1,
        )
        print(
            f"{gain:>6.2f} {result['f1']:>6.3f} {result['precision']:>10.3f} "
            f"{result['recall']:>7.3f} {result['class_ok']:>7.3f}"
        )


if __name__ == "__main__":
    main()
