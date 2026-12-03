"""Experiment 032 diagnostic (validation only): is the readout or the code limiting?

Encodes the frozen screen configuration (K=128, k=4, 4x4 pooling, seed 0) with the
learned and the sampled-patch dictionary, then compares readouts on the same
features: NLMS (20 and 60 epochs), closed-form ridge least squares (the fixed
point LMS approaches), and, as a diagnostic only, a softmax layer trained by Adam.

  python scripts/diagnose_conv_readout.py --data data/mnist --output outputs/x.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy, one_hot

sys.path.insert(0, str(Path(__file__).parent))
import run_conv_competitive_classifier as R  # noqa: E402

from snn.conv_competitive import nlms_readout, standardise  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--winners", type=int, default=4)
    parser.add_argument("--pool", type=int, default=7)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    torch.set_num_threads(4)
    tr, y, va, vy = R.split(args.data)
    out = {"config": vars(args) | {"data": str(args.data), "output": str(args.output)}}
    learned, _ = R.dictionary(tr, args.width, 0, args.device)
    sampled, _ = R.dictionary(tr, args.width, 0, args.device, passes=0)
    for name, weights in (("learned", learned), ("sampled", sampled)):
        th, vh, stats, _ = R.features(
            weights, tr, va, winners=args.winners, pools=(args.pool,), seed=0, device=args.device
        )
        th, vh = standardise(th[args.pool], vh[args.pool])
        row = {"activity": stats}
        readout = nlms_readout(th, y, seed=0)
        row["nlms20_train"] = R.accuracy(th, readout, y)
        row["nlms20_val"] = R.accuracy(vh, readout, vy)
        row["nlms60_val"] = R.accuracy(vh, nlms_readout(th, y, seed=0, epochs=60), vy)
        x, t = th.double(), one_hot(y, 10).double()
        for lam in (1.0, 100.0):
            w = torch.linalg.solve(x.T @ x + lam * torch.eye(x.shape[1], dtype=x.dtype), x.T @ t)
            row[f"ridge{lam:g}_val"] = R.accuracy(vh.double(), w, vy)
        torch.manual_seed(0)
        linear = torch.nn.Linear(th.shape[1], 10)
        optimizer = torch.optim.Adam(linear.parameters(), 1e-3)
        generator = torch.Generator().manual_seed(0)
        for _ in range(20):
            for ids in torch.randperm(len(th), generator=generator).split(256):
                optimizer.zero_grad()
                cross_entropy(linear(th[ids]), y[ids]).backward()
                optimizer.step()
        with torch.no_grad():
            row["softmax_adam_train"] = float((linear(th).argmax(1) == y).double().mean())
            row["softmax_adam_val"] = float((linear(vh).argmax(1) == vy).double().mean())
        out[name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != "activity"}), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
