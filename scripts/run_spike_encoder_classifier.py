"""Experiment 025: screen a spike-trained competitive encoder.

The encoder learns from Bernoulli input spikes and decaying presynaptic traces.
Feature selection is winner-only and local; labels only train the final local
readout. Screen first, then use --freeze once for the held-out test set.
"""

import argparse
import json
from pathlib import Path

import torch

from snn.local_classifier import learn_readout, learn_spike_features, spike_features
from snn.mnist import load


def encode(x, weights, winners, *, steps, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.cat(
        [
            spike_features(batch, weights, winners=winners, steps=steps, generator=generator)
            for batch in x.split(256)
        ]
    )


def accuracy(activity, readout, labels):
    return float(((activity @ readout).argmax(1) == labels).double().mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    images, labels = load(args.data, train=True)
    x = images.flatten(1).to(torch.float32) / 255
    validation_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    train_mask = torch.ones(len(x), dtype=torch.bool)
    train_mask[validation_ids] = False
    train, y, validation, vy = (
        x[train_mask],
        labels[train_mask],
        x[validation_ids],
        labels[validation_ids],
    )
    if args.freeze:
        config = json.loads(args.freeze.read_text())["frozen"]
        images, test_labels = load(args.data, train=False)
        test = images.flatten(1).to(torch.float32) / 255
        results = []
        for seed in (0, 1, 2):
            weights = learn_spike_features(
                train, width=config["width"], steps=config["steps"], seed=seed
            )
            learned = encode(
                train, weights, config["winners"], steps=config["steps"], seed=10 + seed
            )
            readout = learn_readout(learned, y, seed=seed)
            activity = encode(
                test, weights, config["winners"], steps=config["steps"], seed=20 + seed
            )
            initial = learn_spike_features(
                train, width=config["width"], epochs=0, steps=config["steps"], seed=seed
            )
            control = learn_readout(
                encode(train, initial, config["winners"], steps=config["steps"], seed=10 + seed),
                y,
                seed=seed,
            )
            results.append(
                {
                    "seed": seed,
                    "spike_encoder_accuracy": accuracy(activity, readout, test_labels),
                    "no_spike_feature_learning": accuracy(
                        encode(
                            test, initial, config["winners"], steps=config["steps"], seed=20 + seed
                        ),
                        control,
                        test_labels,
                    ),
                }
            )
            print(json.dumps(results[-1]), flush=True)
        report = {"frozen": config, "test_count": len(test), "seed_results": results}
    else:
        screen = []
        for width in (512, 1024):
            for steps in (8, 16):
                weights = learn_spike_features(train, width=width, steps=steps, seed=0)
                for winners in (8, 16):
                    readout = learn_readout(
                        encode(train, weights, winners, steps=steps, seed=10), y, seed=0
                    )
                    row = {
                        "width": width,
                        "steps": steps,
                        "winners": winners,
                        "validation_accuracy": accuracy(
                            encode(validation, weights, winners, steps=steps, seed=20), readout, vy
                        ),
                    }
                    screen.append(row)
                    print(json.dumps(row), flush=True)
        report = {
            "train_count": len(train),
            "validation_count": len(validation),
            "screen": screen,
            "frozen": max(screen, key=lambda row: row["validation_accuracy"]),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
