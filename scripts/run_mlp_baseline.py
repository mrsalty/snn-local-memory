"""Matched-width backprop reference for experiment 033 ("traditional NN").

784-1024-10 ReLU MLP trained end-to-end with backprop (Adam, lr 1e-3, batch 128)
on the same 54,000-image training split. Fixed recipe, no tuning: test accuracy
is reported after 3 epochs (the encoder budget) and after 20 epochs (the
readout budget), seeds 0-2.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from snn.mnist import load


def split(data: Path):
    images, labels = load(data, train=True)
    x = images.flatten(1).to(torch.float32) / 255
    validation_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[validation_ids] = False
    return x[mask], labels[mask], x[validation_ids], labels[validation_ids]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1024)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, y, validation, vy = split(args.data)
    images, test_labels = load(args.data, train=False)
    test = images.flatten(1).to(torch.float32) / 255
    results = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(784, args.width), nn.ReLU(), nn.Linear(args.width, 10))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(seed)
        row = {"seed": seed}
        for epoch in range(1, 21):
            model.train()
            for ids in torch.randperm(len(train), generator=g).split(128):
                opt.zero_grad()
                nn.functional.cross_entropy(model(train[ids]), y[ids]).backward()
                opt.step()
            if epoch in (3, 20):
                model.eval()
                with torch.no_grad():
                    row[f"test_epoch{epoch}"] = float(
                        (model(test).argmax(1) == test_labels).double().mean()
                    )
                    row[f"val_epoch{epoch}"] = float(
                        (model(validation).argmax(1) == vy).double().mean()
                    )
        results.append(row)
        print(json.dumps(row), flush=True)
    summary = {}
    for key in ("test_epoch3", "test_epoch20"):
        v = torch.tensor([r[key] for r in results], dtype=torch.float64)
        summary[key] = {"mean": float(v.mean()), "std": float(v.std())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"data": str(args.data), "seed_results": results, "summary": summary}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
