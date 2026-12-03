"""Fixed MNIST-14 paired-denoising benchmark for the sparse BCPNN prototype.

Default scope is digits 0, 1, and 2 with 100/50/100 train/validation/test
examples per class.  Images are binarized at 14×14; train inputs retain 75% of
active pixels, and validation/test cues retain 50%.  No test results select
parameters.  ``--full`` scales to 1,000/200/1,000 examples per class.

    .venv/bin/python scripts/run_bcpnn_mnist14.py --download
    .venv/bin/python scripts/run_bcpnn_mnist14.py
"""

import argparse
from pathlib import Path

import torch
from torch import Tensor

from snn.bcpnn_eval import completion_metrics, summarise
from snn.bcpnn_reconstruction import fit_paired, recall_paired
from snn.bcpnn_sparse import BCPNNSparseParameters, fit_binary
from snn.bcpnn_sparse import recall as sparse_recall
from snn.mnist import binary_14x14, download, load

CLASSES = (0, 1, 2)
PARAMETERS = BCPNNSparseParameters(
    n_features=196, n_hidden=128, sparsity=0.03, readout_mode="threshold", readout_threshold=0.0
)


def select_by_class(
    images: torch.Tensor, labels: torch.Tensor, per_class: int
) -> tuple[torch.Tensor, Tensor]:
    indices = torch.cat([torch.nonzero(labels == label).flatten()[:per_class] for label in CLASSES])
    return images[indices], labels[indices]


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


def corrupt(activity: torch.Tensor, *, keep: float, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cues = []
    for row in activity:
        active = torch.nonzero(row).flatten()
        count = max(1, int(round(keep * active.numel())))
        cues.append(active[torch.randperm(active.numel(), generator=generator)[:count]])
    return cues


def rows_for_split(
    clean: torch.Tensor,
    labels: torch.Tensor,
    train_clean: torch.Tensor,
    train_labels: torch.Tensor,
    memory,
    sparse_memory,
    *,
    seed: int,
) -> dict[str, list[dict[str, float]]]:
    prototypes = torch.stack([train_clean[train_labels == label].mean(dim=0) for label in CLASSES])
    frequency = (train_clean.mean(dim=0) >= 0.5).to(torch.float64)
    rows = {
        "frequency": [],
        "nearest": [],
        "prototype_label": [],
        "sparse": [],
        "reconstruction": [],
    }
    for cue, target, label in zip(corrupt(clean, keep=0.5, seed=seed), clean, labels, strict=True):
        expected = set(torch.nonzero(target).flatten().tolist())
        nearest_index = int(torch.argmax(train_clean[:, cue].sum(dim=1)))
        prototype_index = int(torch.argmax(prototypes[:, cue].sum(dim=1)))
        predictions = {
            "frequency": set(torch.nonzero(frequency).flatten().tolist()),
            "nearest": set(torch.nonzero(train_clean[nearest_index]).flatten().tolist()),
            "prototype_label": set(
                torch.nonzero(prototypes[prototype_index] >= 0.5).flatten().tolist()
            ),
            "sparse": set(
                sparse_recall(sparse_memory, cue, parameters=PARAMETERS, seed=seed).tolist()
            ),
            "reconstruction": set(
                recall_paired(memory, cue, parameters=PARAMETERS, seed=seed).tolist()
            ),
        }
        for name, predicted in predictions.items():
            row = completion_metrics(predicted, expected)
            predicted_indices = torch.tensor(sorted(predicted), dtype=torch.int64)
            predicted_class = int(torch.argmax(prototypes[:, predicted_indices].sum(dim=1)))
            row["class_ok"] = float(CLASSES[predicted_class] == int(label))
            rows[name].append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument(
        "--download", action="store_true", help="download canonical MNIST IDX files"
    )
    parser.add_argument("--full", action="store_true", help="use the larger fixed subset")
    args = parser.parse_args()
    if args.download:
        download(args.data)
    train_images, train_labels = load(args.data, train=True)
    test_images, test_labels = load(args.data, train=False)
    train_count, validation_count, test_count = (1000, 200, 1000) if args.full else (100, 50, 100)
    train_images, train_labels, validation_images, validation_labels = train_validation_split(
        train_images, train_labels, train_count, validation_count
    )
    train_clean = binary_14x14(train_images)
    validation_clean = binary_14x14(validation_images)
    test_images, test_labels = select_by_class(test_images, test_labels, test_count)
    test_clean = binary_14x14(test_images)
    train_inputs = torch.zeros_like(train_clean)
    for index, cue in enumerate(corrupt(train_clean, keep=0.75, seed=0)):
        train_inputs[index, cue] = 1.0
    memory = fit_paired(train_inputs, train_clean, parameters=PARAMETERS, seed=0)
    sparse_memory = fit_binary(train_inputs, parameters=PARAMETERS, seed=0)
    reports = {
        "validation": rows_for_split(
            validation_clean,
            validation_labels,
            train_clean,
            train_labels,
            memory,
            sparse_memory,
            seed=1,
        ),
        "test": rows_for_split(
            test_clean, test_labels, train_clean, train_labels, memory, sparse_memory, seed=2
        ),
    }
    print(f"subset: MNIST-14 digits {CLASSES}, train={train_count}/class")
    for split, report in reports.items():
        print(f"\n{split}")
        print(f"{'model':<18} {'exact':>7} {'f1':>6} {'precision':>10} {'recall':>7} {'class':>7}")
        for model, rows in report.items():
            result = summarise(rows)
            print(
                f"{model:<18} {result['exact']:>7.3f} {result['f1']:>6.3f} "
                f"{result['precision']:>10.3f} {result['recall']:>7.3f} {result['class_ok']:>7.3f}"
            )


if __name__ == "__main__":
    main()
