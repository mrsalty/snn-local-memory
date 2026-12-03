"""Validation controls for the sparse first-spike decoder."""

import argparse
import json
from pathlib import Path

import torch
from probe_first_spike_learning import encode_first_times
from probe_first_spike_rate_screen import learn
from run_local_classifier import encode
from torch.nn.functional import normalize

from snn.local_classifier import learn_features
from snn.mnist import load
from snn.spike_competitive import learn_spike_readout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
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
    rng = torch.Generator().manual_seed(args.seed)
    initial = normalize(train[torch.randperm(len(train), generator=rng)[:512]], dim=1)
    spike_weights, _, _ = learn(train, initial, args.seed, 0.02)
    rate_weights = learn_features(train, width=512, epochs=3, seed=args.seed)
    results = {}
    for name, weights in (("frozen", initial), ("spike", spike_weights), ("rate", rate_weights)):
        for mode in ("cosine", "timing"):
            if mode == "cosine":
                training = encode(train, weights, 16)
                validation = encode(val, weights, 16)
            else:
                training = encode_first_times(train, weights, args.seed + 10)
                validation = encode_first_times(val, weights, args.seed + 20)
            readout = learn_spike_readout(training, y, seed=args.seed)
            logits = validation @ readout
            assert torch.isfinite(logits).all()
            results[f"{name}_{mode}"] = float((logits.argmax(1) == vy).double().mean())
    record = {"data": str(args.data), "seed": args.seed, "accuracy": results}
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
