"""Reproduce the experiment 026 readout stability diagnostic on MNIST."""

from pathlib import Path

import torch
from torch.nn.functional import normalize

from snn.mnist import load
from snn.spike_competitive import event_features, learn_spike_readout


def main():
    torch.set_num_threads(4)
    images, labels = load(Path("data/mnist"), train=True)
    x = images.flatten(1).float() / 255
    val_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    train_mask = torch.ones(len(x), dtype=torch.bool)
    train_mask[val_ids] = False
    train, train_labels = x[train_mask][:4096], labels[train_mask][:4096]
    validation, val_labels = x[val_ids][:2000], labels[val_ids][:2000]
    generator = torch.Generator().manual_seed(0)
    weights = normalize(train[torch.randperm(len(train), generator=generator)[:512]], dim=1)

    def encode(data, seed):
        rng = torch.Generator().manual_seed(seed)
        return torch.cat([
            event_features(batch, weights, steps=8, threshold=4, inhibition=1, generator=rng)[0]
            for batch in data.split(128)
        ])

    activity, val_activity = encode(train, 10), encode(validation, 20)
    print("mean rate", activity.mean().item())
    print("active features per example", (activity > 0).sum(1).float().mean().item())
    gram = activity.T @ activity / len(activity)
    print("largest Gram eigenvalue", torch.linalg.eigvalsh(gram)[-1].item())
    for name, train_rates, val_rates in (
        ("raw", activity, val_activity),
        ("unit_norm", normalize(activity, dim=1), normalize(val_activity, dim=1)),
    ):
        readout = learn_spike_readout(train_rates, train_labels, epochs=20, seed=0)
        finite = torch.isfinite(readout).float().mean().item()
        accuracy = ((val_rates @ readout).argmax(1) == val_labels).float().mean().item()
        print(name, "finite fraction", finite, "subset accuracy", accuracy)


if __name__ == "__main__":
    main()
