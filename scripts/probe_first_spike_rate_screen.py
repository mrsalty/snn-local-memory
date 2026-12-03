"""Validation-only screen of the first-spike encoder update rate."""

import argparse
import json
from pathlib import Path

import torch
from probe_first_spike_learning import encode_first_times
from torch.nn.functional import normalize

from snn.mnist import load
from snn.spike_competitive import learn_spike_readout


@torch.no_grad()
def learn(x, initial, seed, rate):
    generator = torch.Generator().manual_seed(seed)
    weights = initial.clone()
    wins = torch.zeros(len(weights), dtype=torch.int64)
    silent = 0
    for _ in range(3):
        for ids in torch.randperm(len(x), generator=generator).split(128):
            batch = x[ids]
            voltage = torch.zeros(len(batch), len(weights))
            trace = torch.zeros_like(batch)
            decided = torch.zeros(len(batch), dtype=torch.bool)
            totals = torch.zeros_like(weights)
            counts = torch.zeros(len(weights))
            for _ in range(8):
                spikes = (torch.rand(batch.shape, generator=generator) < batch).float()
                trace.mul_(0.8).add_(spikes)
                current = spikes @ weights.T
                before = voltage.clone()
                voltage += current
                crossed = (voltage >= 4.0) & (~decided[:, None])
                eligible = crossed.any(1)
                if eligible.any():
                    times = ((4.0 - before) / current.clamp_min(1e-12)).masked_fill(
                        ~crossed, float("inf")
                    )
                    winner = times[eligible].argmin(1)
                    totals.index_add_(0, winner, normalize(trace[eligible], dim=1))
                    counts += torch.bincount(winner, minlength=len(weights))
                    decided |= eligible
            active = counts > 0
            wins += counts.to(torch.int64)
            silent += int((~decided).sum())
            weights[active] += rate * (totals[active] / counts[active, None] - weights[active])
            weights = normalize(weights, dim=1)
    return weights, wins, silent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    images, labels = load(args.data, train=True)
    x = images.flatten(1).float() / 255
    val_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[val_ids] = False
    train, y, val, vy = x[mask], labels[mask], x[val_ids], labels[val_ids]
    if args.test:
        test_images, vy = load(args.data, train=False)
        val = test_images.flatten(1).float() / 255
    generator = torch.Generator().manual_seed(args.seed)
    initial = normalize(train[torch.randperm(len(train), generator=generator)[:512]], dim=1)
    results = []
    for rate in args.rates:
        if rate == 0:
            weights = initial
            wins, silent = None, None
        else:
            weights, wins, silent = learn(train, initial, args.seed, rate)
        training = encode_first_times(train, weights, args.seed + 10)
        validation = encode_first_times(val, weights, args.seed + 20)
        readout = learn_spike_readout(training, y, seed=args.seed)
        logits = validation @ readout
        assert torch.isfinite(readout).all() and torch.isfinite(logits).all()
        row = {"rate": rate, "accuracy": float((logits.argmax(1) == vy).float().mean()),
               "active_fraction": float((validation > 0).float().mean()),
               "winner_units": int((wins > 0).sum()) if wins is not None else None,
               "silent_trials": silent}
        results.append(row)
        print(json.dumps(row), flush=True)
    result = {"data": str(args.data), "seed": args.seed, "train_count": len(train),
              "evaluation_split": "test" if args.test else "validation",
              "evaluation_count": len(val), "results": results}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
