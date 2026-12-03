"""Experiment 026: end-to-end event-competitive MNIST/Fashion-MNIST bridge."""

import argparse
import json
from pathlib import Path

import torch

from snn.mnist import load
from snn.spike_competitive import (
    event_features,
    learn_event_features,
    learn_spike_readout,
)

MODEL_KEYS = ("width", "steps", "threshold", "inhibition")
EVENT_KEYS = ("steps", "threshold", "inhibition")


def model_config(row):
    return {key: row[key] for key in MODEL_KEYS}


def event_config(config):
    return {key: config[key] for key in EVENT_KEYS}


def encode(x, weights, config, seed):
    generator = torch.Generator().manual_seed(seed)
    rows, totals = [], {
        "input_spikes": 0,
        "feature_spikes": 0,
        "inhibitory_spikes": 0,
        "synaptic_events": 0,
    }
    for batch in x.split(128):
        rates, metrics = event_features(
            batch, weights, generator=generator, **event_config(config)
        )
        rows.append(rates)
        for key in totals:
            totals[key] += getattr(metrics, key)
    return torch.cat(rows), totals


def score(activity, readout, labels):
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
    train, y = x[train_mask], labels[train_mask]
    validation, vy = x[validation_ids], labels[validation_ids]
    if args.freeze:
        config = model_config(json.loads(args.freeze.read_text())["frozen"])
        test_images, test_labels = load(args.data, train=False)
        test = test_images.flatten(1).to(torch.float32) / 255
        results = []
        for seed in (0, 1, 2):
            weights = learn_event_features(train, seed=seed, **config)
            learned, train_events = encode(train, weights, config, 10 + seed)
            readout = learn_spike_readout(learned, y, seed=seed)
            activity, test_events = encode(test, weights, config, 20 + seed)
            results.append(
                {
                    "seed": seed,
                    "accuracy": score(activity, readout, test_labels),
                    "train_events": train_events,
                    "test_events": test_events,
                }
            )
            print(json.dumps(results[-1]), flush=True)
        report = {"frozen": config, "test_count": len(test), "seed_results": results}
    else:
        screen = []
        for width in (512, 1024):
            for threshold, inhibition in ((4.0, 1.0), (8.0, 2.0)):
                config = {
                    "width": width,
                    "steps": 8,
                    "threshold": threshold,
                    "inhibition": inhibition,
                }
                weights = learn_event_features(train, seed=0, **config)
                activity, events = encode(validation, weights, config, 20)
                train_activity, _ = encode(train, weights, config, 10)
                readout = learn_spike_readout(train_activity, y, seed=0)
                row = {
                    **config,
                    "validation_accuracy": score(activity, readout, vy),
                    "validation_events": events,
                }
                screen.append(row)
                print(json.dumps(row), flush=True)
        report = {
            "train_count": len(train),
            "validation_count": len(validation),
            "screen": screen,
            "frozen": model_config(max(screen, key=lambda row: row["validation_accuracy"])),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
