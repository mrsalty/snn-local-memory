"""Screen causal windows opened by the first feature spike."""

import argparse
import json
from pathlib import Path

import torch
from probe_first_spike_rate_screen import learn
from torch.nn.functional import normalize

from snn.mnist import load
from snn.spike_competitive import learn_spike_readout


@torch.no_grad()
def crossing_times(x, weights, seed):
    rng = torch.Generator().manual_seed(seed)
    rows = []
    for batch in x.split(128):
        voltage = torch.zeros(len(batch), len(weights))
        times = torch.full_like(voltage, torch.inf)
        for step in range(8):
            spikes = (torch.rand(batch.shape, generator=rng) < batch).float()
            current = spikes @ weights.T
            before = voltage.clone()
            voltage += current
            crossed = (voltage >= 4) & times.isinf()
            times[crossed] = step + (4 - before[crossed]) / current[crossed]
        rows.append(times)
    return torch.cat(rows)


def window_features(times, width, relative):
    """First event triggers the timer. Each feature integrates until it closes."""
    first = times.amin(dim=1, keepdim=True)
    duration = width * first if relative else width
    close = (first + duration).clamp_max(8)
    return normalize((close - times).clamp_min(0), dim=1)


def ranked_features(times):
    values, indices = times.topk(17, dim=1, largest=False)
    boundary = values[:, -1:].clamp_max(8)
    activity = torch.zeros_like(times)
    activity.scatter_(1, indices[:, :16], (boundary - values[:, :16]).clamp_min(0))
    return normalize(activity, dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--widths", type=float, nargs="+", default=[0.02, 0.04, 0.08, 0.16])
    parser.add_argument("--relative", action="store_true")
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
    train_times = crossing_times(train, learned, args.seed + 10)
    val_times = crossing_times(val, learned, args.seed + 20)
    results = {}
    for width in (None, *args.widths):
        if width is None:
            tr, va = ranked_features(train_times), ranked_features(val_times)
        else:
            tr = window_features(train_times, width, args.relative)
            va = window_features(val_times, width, args.relative)
        logits = va @ learn_spike_readout(tr, y, seed=args.seed)
        assert torch.isfinite(logits).all()
        counts = va.ne(0).sum(1).float()
        results[str(width)] = {
            "accuracy": float((logits.argmax(1) == vy).float().mean()),
            "mean_retained": float(counts.mean()),
            "p95_retained": float(torch.quantile(counts, 0.95)),
        }
        print(str(width), results[str(width)], flush=True)
    record = {"data": str(args.data), "seed": args.seed,
              "relative": args.relative, "results": results}
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
