"""Runner for the team CIFAR-10 local ladder (docs/experiments/team_cifar_local_ladder.md).

  PYTHONPATH=src python examples/team_cifar_local_ladder.py --data cifar --arms kp sampled \
      --depth 4 --seed 0 --mode analog --out runs/x.json [--test] [--encode-modes analog,if]
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.functional import pad

from snn import cifar, mnist
from snn.cifar_ladder import READOUT, encode_local, softmax_delta_readout
from snn.local_ladder import LocalConfig, build_ladder

DATA = Path("data")


def load(name: str, test: bool):
    if name == "cifar":
        d = cifar.load_split(DATA / "cifar-10")
        tr, va, te = d["train"], d["val"], d["test"]
        return tr[0], tr[1], va[0], va[1], (te if test else None)
    # Fashion wiring check: grey -> 3 identical channels, zero-padded 28 -> 32.
    def prep(x):
        return pad(x[:, None].expand(-1, 3, -1, -1), (2, 2, 2, 2))

    x, y = mnist.load(DATA / "fashion-mnist", train=True)
    val = torch.cat([torch.where(y == c)[0][-600:] for c in range(10)])
    keep = torch.ones(len(y), dtype=torch.bool)
    keep[val] = False
    te = None
    if test:
        a, b = mnist.load(DATA / "fashion-mnist", train=False)
        te = (prep(a), b)
    return prep(x[keep]), y[keep], prep(x[val]), y[val], te


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="cifar")
    p.add_argument("--arms", nargs="+", default=["kp"])
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", default="analog", help="coding used while training")
    p.add_argument("--encode-modes", default=None, help="default: the training mode")
    p.add_argument("--eta", type=float, default=0.01)
    p.add_argument("--exact-lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--test", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(3)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = LocalConfig(mode=a.mode, eta=a.eta, exact_lr=a.exact_lr, epochs=a.epochs, device=dev)
    tr, ty, va, vy, te = load(a.data, a.test)
    if a.train_limit:
        tr, ty = tr[: a.train_limit], ty[: a.train_limit]
    modes = (a.encode_modes or a.mode).split(",")
    results = {"config": asdict(cfg), "args": vars(a), "readout": READOUT, "rows": []}
    out = Path(a.out)
    for arm in a.arms:
        t0 = time.time()
        weights, infos = build_ladder(tr, ty, cfg, arm=arm, depth=a.depth, seed=a.seed)
        train_s = time.time() - t0
        print("layers:", json.dumps(infos), flush=True)
        for mode in modes:
            t1 = time.time()
            ftr, st = encode_local(tr, weights, mode=mode, device=dev)
            fva, _ = encode_local(va, weights, mode=mode, device=dev)
            fte = encode_local(te[0], weights, mode=mode, device=dev)[0] if te else None
            enc_s = time.time() - t1
            col = 0
            for d in range(1, a.depth + 1):
                side = 32 // 2**d
                col += weights[d - 1].shape[0] * min(4, side) ** 2
                evals = {"val": (fva[:, :col], vy)}
                if fte is not None:
                    evals["test"] = (fte[:, :col], te[1])
                t2 = time.time()
                acc = softmax_delta_readout(
                    ftr[:, :col], ty, evals, seed=a.seed, device=dev,
                    epochs=READOUT["epochs"], lr=READOUT["lr"], eps=READOUT["eps"],
                    batch=READOUT["batch"],
                )
                events = st["synaptic_events_per_image_by_layer"][:d]
                row = {
                    "arm": arm, "depth": d, "seed": a.seed, "train_mode": a.mode,
                    "mode": mode, **acc, "features": col,
                    "conv_params": sum(w.numel() for w in weights[:d]),
                    "readout_params": col * 10,
                    "input_spikes_per_image": st["input_spikes_per_image"],
                    "layer_spikes_per_image": st["layer_spikes_per_image"][:d],
                    "feature_spikes_per_image": sum(st["layer_spikes_per_image"][:d]),
                    "synaptic_events_per_image": sum(events),
                    "ladder_train_seconds_total_D4build": train_s,
                    "train_seconds_to_depth": sum(i["train_seconds"] for i in infos[:d]),
                    "encode_seconds": enc_s, "readout_seconds": time.time() - t2,
                    "layer_info": infos[:d],
                }
                results["rows"].append(row)
                print(json.dumps({k: v for k, v in row.items() if k != "layer_info"}), flush=True)
                out.write_text(json.dumps(results, indent=1))
            del ftr, fva, fte
    print("done", flush=True)


if __name__ == "__main__":
    main()
