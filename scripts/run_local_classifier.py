"""Experiment 024: validation-selected local classifier and full-MNIST confirmation.

Screen: --output outputs/local-screen.json
Confirm: --freeze outputs/local-screen.json --output outputs/local-confirm.json
Uses 54,000 official training examples and a disjoint stratified 6,000 validation
set. Test is loaded only with --freeze. Model selection never reads test labels.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from snn.local_classifier import features, learn_features, learn_readout, spike_rates
from snn.mnist import load


def accuracy(scores, labels):
    return float((scores.argmax(1) == labels).double().mean())


def evaluate(h, readout, labels):
    prediction = (h @ readout).argmax(1)
    confusion = torch.bincount(labels * 10 + prediction, minlength=100).reshape(10, 10)
    return {"accuracy": accuracy(h @ readout, labels), "confusion": confusion.tolist()}


def encode(x, weights, winners):
    return torch.cat([features(batch, weights, winners=winners) for batch in x.split(512)])


def backprop(x, labels, test, *, seed, hidden=False):
    torch.manual_seed(seed)
    model = (
        torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], 512), torch.nn.ReLU(), torch.nn.Linear(512, 10)
        )
        if hidden
        else torch.nn.Linear(x.shape[1], 10)
    ).to(x.dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(20):
        for ids in torch.randperm(len(x), generator=generator).split(256):
            optimizer.zero_grad()
            loss = cross_entropy(model(x[ids]), labels[ids])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return model(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    images, labels = load(args.data, train=True)
    # Full 28x28 grayscale is a separate supervised task from MNIST-14 denoising.
    x = images.flatten(1).to(torch.float32) / 255
    validation_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[validation_ids] = False
    train, y = x[mask], labels[mask]
    validation, vy = x[validation_ids], labels[validation_ids]
    report = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "train_count": len(train),
        "validation_count": len(validation),
        "dtype": "float32",
        "threads": 4,
        "encoder_epochs": 3,
        "readout_epochs": 20,
        "seed_results": [],
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), Path("src/snn/local_classifier.py")]
        },
        "dataset_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(args.data.glob("*.gz"))
        },
    }
    if not args.freeze:
        rows = []
        for width in (256, 512, 1024):
            start = time.perf_counter()
            w = learn_features(train, width=width, seed=0)
            for k in (4, 16):
                h, v = encode(train, w, k), encode(validation, w, k)
                readout = learn_readout(h, y, seed=0)
                row = {
                    "width": width,
                    "winners": k,
                    "validation_accuracy": accuracy(v @ readout, vy),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
            print(f"width {width}: {time.perf_counter() - start:.1f}s", flush=True)
        report["screen"] = rows
        report["frozen"] = max(rows, key=lambda row: row["validation_accuracy"])
    else:
        frozen_report = json.loads(args.freeze.read_text())
        config = frozen_report["frozen"]
        report["frozen"] = config
        report["freeze_sha256"] = hashlib.sha256(args.freeze.read_bytes()).hexdigest()
        images, ty = load(args.data, train=False)
        test = images.flatten(1).to(torch.float32) / 255
        report["test_count"] = len(test)
        # One predefined stress condition; no tuning using its test results.
        generator = torch.Generator().manual_seed(2026)
        masked = test * (torch.rand(test.shape, generator=generator) < 0.5)
        for seed in (0, 1, 2):
            start = time.perf_counter()
            w = learn_features(train, width=config["width"], seed=seed)
            h = encode(train, w, config["winners"])
            readout = learn_readout(h, y, seed=seed)
            th = encode(test, w, config["winners"])
            # Readout-only spike learning: presynaptic IF counts drive local updates.
            # Encoder is still rate-trained, and the output error is analog.
            spike_readout = learn_readout(spike_rates(h, steps=32), y, seed=seed)
            row = {
                "seed": seed,
                "local": evaluate(th, readout, ty),
                "local_seconds": time.perf_counter() - start,
                "masked": evaluate(encode(masked, w, config["winners"]), readout, ty),
                "if_32": evaluate(spike_rates(th, steps=32), readout, ty),
                "if_128": evaluate(spike_rates(th, steps=128), readout, ty),
                "spike_trained_readout_32": evaluate(spike_rates(th, steps=32), spike_readout, ty),
                "parameter_count": w.numel() + readout.numel(),
            }
            # Same initial data-derived centers, but no Hebbian updates.
            initial = learn_features(train, width=config["width"], epochs=0, seed=seed)
            rh = encode(train, initial, config["winners"])
            rv = learn_readout(rh, y, seed=seed)
            row["no_feature_learning"] = evaluate(encode(test, initial, config["winners"]), rv, ty)
            row["linear_softmax"] = accuracy(backprop(train, y, test, seed=seed), ty)
            row["mlp_backprop"] = accuracy(backprop(train, y, test, seed=seed, hidden=True), ty)
            # A shuffled-label control tests inadvertent access to evaluation labels.
            shuffled = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))]
            control = learn_readout(h, shuffled, seed=seed)
            row["shuffled_labels"] = accuracy(th @ control, ty)
            report["seed_results"].append(row)
            print(
                json.dumps(
                    {k: (v["accuracy"] if isinstance(v, dict) else v) for k, v in row.items()}
                ),
                flush=True,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
