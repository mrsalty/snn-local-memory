"""Validation-only diagnostic for experiment 026's readout stability."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.functional import normalize

from snn.mnist import load
from snn.spike_competitive import event_features, learn_event_features, learn_spike_readout


def encode(x, weights, seed, steps, threshold, inhibition):
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for batch in x.split(128):
        rates, _ = event_features(batch, weights, steps=steps, threshold=threshold,
                                  inhibition=inhibition, generator=generator)
        rows.append(rates)
    return torch.cat(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--threshold', type=float, default=4.0)
    parser.add_argument('--inhibition', type=float, default=1.0)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    images, labels = load(Path('data/mnist'), train=True)
    x = images.flatten(1).float() / 255
    val_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[val_ids] = False
    train, y, val, vy = x[mask], labels[mask], x[val_ids], labels[val_ids]
    generator = torch.Generator().manual_seed(0)
    frozen = normalize(train[torch.randperm(len(train), generator=generator)[:512]].clone(), dim=1)
    start = time.monotonic()
    learned = learn_event_features(train, width=512, epochs=3, steps=args.steps,
                                   threshold=args.threshold, inhibition=args.inhibition, seed=0)
    rows = []
    for name, weights in [('learned', learned), ('frozen', frozen)]:
        tr = encode(train, weights, 10, args.steps, args.threshold, args.inhibition)
        va = encode(val, weights, 20, args.steps, args.threshold, args.inhibition)
        for normalised in (False, True):
            a, b = (normalize(tr, dim=1), normalize(va, dim=1)) if normalised else (tr, va)
            readout = learn_spike_readout(a, y, seed=0)
            logits = b @ readout
            row = {'encoder': name, 'normalised': normalised,
                   'readout_finite': bool(torch.isfinite(readout).all()),
                   'logits_finite': bool(torch.isfinite(logits).all()),
                   'validation_accuracy': float((logits.argmax(1) == vy).float().mean()),
                   'mean_active_fraction': float((va > 0).float().mean()),
                   'mean_rate': float(va.mean()),
                   'elapsed_s': time.monotonic() - start}
            rows.append(row)
            print(json.dumps(row), flush=True)
    report = {'config': vars(args) | {'output': str(args.output)}, 'seed': 0,
              'train_count': len(train), 'validation_count': len(val), 'results': rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
