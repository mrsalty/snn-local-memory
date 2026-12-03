"""Validation-only class and feature-use diagnostics for the first-spike race."""

import json
from pathlib import Path

import torch
from probe_first_spike_learning import encode_first_times, learn_race
from torch.nn.functional import normalize

from snn.mnist import load
from snn.spike_competitive import learn_spike_readout


def main():
    torch.set_num_threads(4)
    images, labels = load(Path('data/fashion-mnist'), train=True)
    x = images.flatten(1).float() / 255
    val_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[val_ids] = False
    train, y, val, vy = x[mask], labels[mask], x[val_ids], labels[val_ids]
    for seed in range(3):
        rng = torch.Generator().manual_seed(seed)
        initial = normalize(train[torch.randperm(len(train), generator=rng)[:512]].clone(), dim=1)
        learned, wins, _ = learn_race(train, initial, seed)
        win_fraction = wins.float() / wins.sum()
        for name, weights in [('frozen', initial), ('learned', learned)]:
            training = encode_first_times(train, weights, seed + 10)
            validation = encode_first_times(val, weights, seed + 20)
            readout = learn_spike_readout(training, y, seed=seed)
            assert torch.isfinite(readout).all()
            prediction = (validation @ readout).argmax(1)
            recalls = [float((prediction[vy == c] == c).float().mean()) for c in range(10)]
            usage = (validation > 0).float().mean(0)
            proportions = usage / usage.sum()
            pairs = weights @ weights.T
            off = (pairs.sum() - pairs.trace()) / (512 * 511)
            means = torch.stack([validation[vy == c].mean(0) for c in range(10)])
            within = (validation - means[vy]).square().sum(1).mean()
            between = (means - means.mean(0)).square().sum(1).mean()
            row = {
                'seed': seed,
                'name': name,
                'accuracy': float((prediction == vy).float().mean()),
                'class_recalls': recalls,
                'mean_pairwise_weight_cos': float(off),
                'effective_active_features': float(proportions.square().sum().reciprocal()),
                'between_within_ratio': float(between / within),
                'effective_wins': float(win_fraction.square().sum().reciprocal()),
            }
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
