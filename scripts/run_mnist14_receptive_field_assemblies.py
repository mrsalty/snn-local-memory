"""Screen learned local receptive-field inputs for all-digit MNIST-14 recall.

Patch codebooks learn only from corrupted training inputs. Their sparse
location-by-code activity replaces raw pixels as the competitive decoder input;
clean images remain the paired output targets.

    .venv/bin/python scripts/run_mnist14_receptive_field_assemblies.py
    .venv/bin/python scripts/run_mnist14_receptive_field_assemblies.py --confirm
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
from snn.receptive_field import ReceptiveFieldParameters, encode
from snn.receptive_field import fit as fit_receptive_field


@dataclass(frozen=True)
class Configuration:
    n_codes: int
    threshold: float


SCREEN = tuple(
    Configuration(n_codes, threshold) for n_codes in (4, 8, 16) for threshold in (0.3, 0.4, 0.5)
)
# Filled only after the validation screen, before the held-out confirmation run.
FROZEN = Configuration(n_codes=8, threshold=0.4)
N_ASSEMBLIES = 256
PRESENTATIONS = 50_000


def score(
    configuration: Configuration,
    clean: torch.Tensor,
    labels: torch.Tensor,
    memory,
    receptive_field,
    class_prototypes: torch.Tensor,
    *,
    seed: int,
) -> dict[str, float]:
    parameters = CompetitiveAssemblyParameters(
        n_features=memory.input_prototypes.shape[1],
        n_assemblies=N_ASSEMBLIES,
        presentations=PRESENTATIONS,
        output_threshold=configuration.threshold,
    )
    rows = []
    for cue, target, label in zip(corrupt(clean, keep=0.5, seed=seed), clean, labels, strict=True):
        cue_activity = torch.zeros(1, clean.shape[1], dtype=torch.float64)
        cue_activity[0, cue] = 1.0
        encoded_cue = torch.nonzero(encode(receptive_field, cue_activity)[0]).flatten()
        predicted = set(recall(memory, encoded_cue, parameters=parameters).tolist())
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
    configurations = (FROZEN,) if args.confirm else SCREEN
    models = {}
    print(f"{'codes':>6} {'threshold':>9} {'f1':>6} {'precision':>10} {'recall':>7} {'class':>7}")
    for configuration in configurations:
        if configuration.n_codes not in models:
            receptive_parameters = ReceptiveFieldParameters(n_codes=configuration.n_codes)
            receptive_field = fit_receptive_field(
                train_inputs, parameters=receptive_parameters, seed=0
            )
            encoded_train = encode(receptive_field, train_inputs)
            decoder_parameters = CompetitiveAssemblyParameters(
                n_features=encoded_train.shape[1],
                n_assemblies=N_ASSEMBLIES,
                presentations=PRESENTATIONS,
            )
            models[configuration.n_codes] = (
                receptive_field,
                fit(encoded_train, train_clean, parameters=decoder_parameters, seed=0),
            )
        receptive_field, memory = models[configuration.n_codes]
        result = score(
            configuration,
            evaluation_clean,
            evaluation_labels,
            memory,
            receptive_field,
            class_prototypes,
            seed=2 if args.confirm else 1,
        )
        print(
            f"{configuration.n_codes:>6} {configuration.threshold:>9.1f} "
            f"{result['f1']:>6.3f} {result['precision']:>10.3f} "
            f"{result['recall']:>7.3f} {result['class_ok']:>7.3f}"
        )


if __name__ == "__main__":
    main()
