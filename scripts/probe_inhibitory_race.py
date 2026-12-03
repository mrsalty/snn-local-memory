"""Validation-only delayed inhibitory circuit probe for experiment 031."""

import argparse
import json
from pathlib import Path

import torch
from probe_first_spike_learning import encode_first_times, learn_race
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
        times = torch.full_like(voltage, 8.0)
        fired = torch.zeros_like(voltage, dtype=torch.bool)
        inhibition = torch.zeros(len(batch), 1)
        for step in range(8):
            spikes = (torch.rand(batch.shape, generator=rng) < batch).float()
            current = (spikes @ weights.T) / subdivisions
            for substep in range(subdivisions):
                voltage += current - gain * inhibition
                new = (voltage >= 4) & ~fired
                times[new] = step + (substep + 1) / subdivisions
                fired |= new
                inhibition = new.sum(1, keepdim=True)
        # A fixed-time decaying postsynaptic trace conveys first-spike timing.
        activity = torch.where(fired, torch.exp(-(8 - times) / 4), 0.0)
        rows.append(activity)
    return normalize(torch.cat(rows), dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gain", type=float, default=0.1)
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
    learned, _, _ = learn_race(train, initial, args.seed)
    results = {}
    for mode in ("inhibition", "rank"):
        for name, weights in (("learned", learned), ("frozen", initial)):
            if mode == "inhibition":
                tr = inhibitory_features(train, weights, args.seed + 10, args.gain)
                va = inhibitory_features(val, weights, args.seed + 20, args.gain)
            else:
                tr = encode_first_times(train, weights, args.seed + 10)
                va = encode_first_times(val, weights, args.seed + 20)
            readout = learn_spike_readout(tr, y, seed=args.seed)
            assert torch.isfinite(readout).all()
            results[f"{mode}_{name}"] = {
                "accuracy": float(((va @ readout).argmax(1) == vy).float().mean()),
                "active_features": float((va != 0).sum(1).float().mean()),
                "silent_fraction": float((va == 0).all(1).float().mean()),
            }
            print(mode, name, results[f"{mode}_{name}"], flush=True)
    args.output.write_text(json.dumps({"data": str(args.data), "seed": args.seed,
                                       "gain": args.gain, "results": results}, indent=2))


if __name__ == "__main__":
    main()
