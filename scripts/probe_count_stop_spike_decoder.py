"""Compare causal count-stop inference with a centralized spike-ranking reference."""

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
def count_stop_features(x, weights, seed, subdivisions, quota=17):
    """Stop subsequent threshold crossings after a population counter reaches quota."""
    rng = torch.Generator().manual_seed(seed)
    rows = []
    stats = []
    for batch in x.split(128):
        voltage = torch.zeros(len(batch), len(weights))
        times = torch.full_like(voltage, float("inf"))
        spike_count = torch.zeros(len(batch), dtype=torch.long)
        stop = torch.full((len(batch),), 8.0)
        delivered_input = torch.zeros(len(batch), dtype=torch.long)
        full_input = torch.zeros_like(delivered_input)
        for step in range(8):
            spikes = torch.rand(batch.shape, generator=rng) < batch
            input_count = spikes.sum(1)
            full_input += input_count
            delivered_input += input_count * (spike_count < quota)
            if (spike_count >= quota).all():
                continue
            current = (spikes.float() @ weights.T) / subdivisions
            for substep in range(subdivisions):
                alive = spike_count < quota
                if not alive.any():
                    break
                previous = voltage
                voltage = voltage + current
                crossing = (voltage >= 4) & times.isinf() & alive[:, None]
                offset = (4 - previous[crossing]) / current[crossing]
                times[crossing] = step + (substep + offset) / subdivisions
                spike_count += crossing.sum(1)
                stop[alive & (spike_count >= quota)] = step + (substep + 1) / subdivisions
        # A trace ramps after its local first spike and is sampled at the stop signal.
        rows.append((stop[:, None] - times).clamp_min(0))
        stats.append(torch.stack((spike_count, stop, delivered_input, full_input), dim=1))
    return torch.cat(rows), torch.cat(stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subdivisions", type=int, nargs="+", default=[8, 32, 128])
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(subdivisions < 1 for subdivisions in args.subdivisions):
        parser.error("--subdivisions requires positive integers")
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
    learned, _, _ = learn(train, initial, args.seed, 0.02)
    training = encode_first_times(train, learned, args.seed + 10)
    readout = learn_spike_readout(training, y, seed=args.seed)
    reference = encode_first_times(val, learned, args.seed + 20)
    assert torch.isfinite(readout).all()
    results = {
        "rank_accuracy": float(((reference @ readout).argmax(1) == vy).float().mean()),
    }
    for subdivisions in args.subdivisions:
        features, stats = count_stop_features(val, learned, args.seed + 20, subdivisions)
        logits = features @ readout
        assert torch.isfinite(logits).all()
        spikes, stop, delivered_input, full_input = stats.T
        results[str(subdivisions)] = {
            "accuracy": float((logits.argmax(1) == vy).float().mean()),
            "feature_spikes_per_image": float(spikes.mean()),
            "mean_stop_step": float(stop.mean()),
            "fraction_overshoot": float(spikes.gt(17).float().mean()),
            "modeled_input_event_ratio": float(delivered_input.sum() / full_input.sum()),
        }
    record = {
        "data": str(args.data),
        "seed": args.seed,
        "split": "test" if args.test else "validation",
        "train_count": len(train),
        "evaluation_count": len(val),
        "results": results,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
