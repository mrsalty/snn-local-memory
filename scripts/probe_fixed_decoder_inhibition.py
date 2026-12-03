"""Compare inhibition with fixed first-spike weights and timing readout."""

import argparse
import json
from pathlib import Path

import torch
from probe_first_spike_learning import encode_first_times
from probe_first_spike_rate_screen import learn
from torch.nn.functional import normalize

from snn.mnist import load
from snn.spike_competitive import learn_spike_readout


@torch.no_grad()
def inhibitory_features(x, weights, seed, gain, subdivisions=8):
    """One spike per feature; shared inhibitory feedback arrives next substep."""
    rng = torch.Generator().manual_seed(seed)
    rows = []
    for batch in x.split(128):
        voltage = torch.zeros(len(batch), len(weights))
        times = torch.full_like(voltage, float("inf"))
        fired = torch.zeros_like(voltage, dtype=torch.bool)
        inhibition = torch.zeros(len(batch), 1)
        for step in range(8):
            spikes = (torch.rand(batch.shape, generator=rng) < batch).float()
            current = (spikes @ weights.T) / subdivisions
            for substep in range(subdivisions):
                delta = current - gain * inhibition
                previous = voltage.clone()
                voltage += delta
                new = (voltage >= 4) & ~fired
                fraction = (4 - previous[new]) / delta[new]
                times[new] = step + (substep + fraction) / subdivisions
                fired |= new
                inhibition = new.sum(1, keepdim=True)
        values, indices = times.topk(17, dim=1, largest=False)
        boundary = torch.where(torch.isfinite(values[:, -1:]), values[:, -1:], 8.0)
        activity = torch.zeros_like(times)
        activity.scatter_(1, indices[:, :16], (boundary - values[:, :16]).clamp_min(0))
        rows.append((activity, fired.sum(1)))
    activity = normalize(torch.cat([row[0] for row in rows]), dim=1)
    return activity, torch.cat([row[1] for row in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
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
    learned, _, _ = learn(train, initial, args.seed, 0.02)
    training = encode_first_times(train, learned, args.seed + 10)
    readout = learn_spike_readout(training, y, seed=args.seed)
    reference = encode_first_times(val, learned, args.seed + 20)
    assert torch.isfinite(readout).all()
    results = {}
    for gain in (0.0, 0.1, 2.0):
        features, spikes = inhibitory_features(val, learned, args.seed + 20, gain)
        if gain == 0:
            torch.testing.assert_close(features, reference, atol=2e-5, rtol=2e-5)
        results[str(gain)] = {
            "accuracy": float(((features @ readout).argmax(1) == vy).float().mean()),
            "feature_spikes_per_image": float(spikes.float().mean()),
            "active_readout_features": float(features.ne(0).sum(1).float().mean()),
            "fraction_fewer_than_17_spikes": float(spikes.lt(17).float().mean()),
        }
    record = {"data": str(args.data), "seed": args.seed, "results": results}
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
