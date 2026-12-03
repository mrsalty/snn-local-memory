"""Audit the legacy digit probe on clean inputs and freeze its interpretation.

Reports evaluator accuracy, not a new model result. No parameters are selected.
"""

import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from snn.competitive_assembly import CompetitiveAssemblyParameters, fit
from snn.mnist import binary_14x14, load


def main():
    images, labels = load(Path("data/mnist"), train=True)
    test, truth = load(Path("data/mnist"), train=False)
    train, test = binary_14x14(images), binary_14x14(test)
    ids = torch.cat([torch.where(labels == c)[0][:1000] for c in range(10)])
    prototypes = torch.stack([train[ids][labels[ids] == c].mean(0) for c in range(10)])
    scores = {
        "legacy_overlap": test @ prototypes.T,
        "cosine": normalize(test, dim=1) @ normalize(prototypes, dim=1).T,
        "euclidean": 2 * test @ prototypes.T - prototypes.square().sum(1),
    }
    result = {
        "clean_image_probe_accuracy": {
            name: float((value.argmax(1) == truth).double().mean())
            for name, value in scores.items()
        },
        "official_test_class_counts": torch.bincount(truth).tolist(),
        "legacy_sliced_test_count": sum(min(1000, int(n)) for n in torch.bincount(truth)),
        "official_test_count": len(truth),
    }
    # Reproduce the old frozen decoder and compare readouts of the SAME output.
    inputs = train[ids].clone()
    inputs.zero_()
    generator = torch.Generator().manual_seed(0)
    for i, row in enumerate(train[ids]):
        active = row.nonzero().flatten()
        chosen = active[
            torch.randperm(len(active), generator=generator)[: round(0.75 * len(active))]
        ]
        inputs[i, chosen] = 1
    memory = fit(
        inputs,
        train[ids],
        parameters=CompetitiveAssemblyParameters(
            n_assemblies=256, presentations=50_000, output_threshold=0.4
        ),
        seed=0,
    )
    test_ids = torch.cat([torch.where(truth == c)[0][:1000] for c in range(10)])
    generator = torch.Generator().manual_seed(2)
    cues = torch.zeros_like(test[test_ids])
    for i, row in enumerate(test[test_ids]):
        active = row.nonzero().flatten()
        chosen = active[
            torch.randperm(len(active), generator=generator)[: round(0.5 * len(active))]
        ]
        cues[i, chosen] = 1
    winners = (
        cues @ memory.input_prototypes.T / memory.input_prototypes.sum(1).clamp_min(1e-6).sqrt()
    ).argmax(1)
    reconstructed = (memory.output_prototypes[winners] >= 0.4).double()
    result["same_reconstruction_probe_accuracy"] = {
        "legacy_overlap": float(
            ((reconstructed @ prototypes.T).argmax(1) == truth[test_ids]).double().mean()
        ),
        "cosine": float(
            (
                (normalize(reconstructed, dim=1) @ normalize(prototypes, dim=1).T).argmax(1)
                == truth[test_ids]
            )
            .double()
            .mean()
        ),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
