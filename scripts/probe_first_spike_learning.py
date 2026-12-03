"""Exploratory validation-only first-spike learning probe.

Competition uses a centralized earliest threshold-crossing arbiter; interpolation
breaks discrete-time simultaneous spikes. It is not a local inhibitory circuit.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from snn.mnist import load
from snn.spike_competitive import event_features, learn_spike_readout


@torch.no_grad()
def learn_race(x, initial, seed):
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
                    # Interpolated crossing selects one first spike among simultaneous cells.
                    times = ((4.0 - before) / current.clamp_min(1e-12)).masked_fill(
                        ~crossed, float('inf')
                    )
                    winner = times[eligible].argmin(1)
                    totals.index_add_(0, winner, normalize(trace[eligible], dim=1))
                    counts += torch.bincount(winner, minlength=len(weights))
                    decided |= eligible
            active = counts > 0
            wins += counts.to(torch.int64)
            silent += int((~decided).sum())
            weights[active] += 0.2 * (totals[active] / counts[active, None] - weights[active])
            weights = normalize(weights, dim=1)
    return weights, wins, silent


def encode(x, weights, seed):
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for batch in x.split(128):
        rates, _ = event_features(batch, weights, steps=8, threshold=4, inhibition=1,
                                  generator=generator)
        rows.append(rates)
    return normalize(torch.cat(rows), dim=1)


def encode_first_times(x, weights, seed):
    """Top-16 first-spike relative latencies using centralized arbitration."""
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for batch in x.split(128):
        voltage = torch.zeros(len(batch), len(weights))
        times = torch.full_like(voltage, float('inf'))
        for step in range(8):
            spikes = (torch.rand(batch.shape, generator=generator) < batch).float()
            current = spikes @ weights.T
            previous = voltage.clone()
            voltage += current
            crossed = (voltage >= 4) & torch.isinf(times)
            fractional = (4 - previous) / current.clamp_min(1e-12)
            times[crossed] = (step + fractional)[crossed]
        values, indices = times.topk(17, dim=1, largest=False)
        # A nonfiring 17th unit marks the observation window end.
        boundary = torch.where(torch.isfinite(values[:, -1:]), values[:, -1:], 8.0)
        activity = torch.zeros_like(times)
        evidence = (boundary - values[:, :16]).clamp_min(0)
        activity.scatter_(1, indices[:, :16], evidence)
        rows.append(normalize(activity, dim=1))
    return torch.cat(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--data', type=Path, default=Path('data/mnist'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    images, labels = load(args.data, train=True)
    x = images.flatten(1).float() / 255
    val_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[val_ids] = False
    train, y, val, vy = x[mask], labels[mask], x[val_ids], labels[val_ids]
    generator = torch.Generator().manual_seed(args.seed)
    initial = normalize(train[torch.randperm(len(train), generator=generator)[:512]], dim=1)
    learned, wins, silent = learn_race(train, initial, args.seed)
    results = {}
    for code, encoder in [('event_rates', encode), ('first_spike_times', encode_first_times)]:
        for name, weights in [('learned', learned), ('frozen', initial)]:
            training = encoder(train, weights, args.seed + 10)
            validation = encoder(val, weights, args.seed + 20)
            readout = learn_spike_readout(training, y, seed=args.seed)
            assert torch.isfinite(readout).all()
            results[f'{code}_{name}'] = {
                'accuracy': float(((validation @ readout).argmax(1) == vy).float().mean()),
                'active_fraction': float((validation > 0).float().mean()),
            }
    result = {'data': str(args.data), 'seed': args.seed, 'train_count': len(train),
              'validation_count': len(val), 'results': results,
              'winner_units': int((wins > 0).sum()), 'silent_trials': silent,
              'training_trials': len(train) * 3}
    print(json.dumps(result), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
