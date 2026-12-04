"""R1' / R2-long backprop ceilings (docs/experiments/team_cifar_backprop_ceilings.md).

  run   --arm r1p|r2 --depth D --seed S --lr LR [--val-only] [--epochs E]
  smoke --arm r1p|r2 --depth D            (timing only: 30 steps, nothing evaluated)

Rows are appended to outputs/cifar_ceiling/results.jsonl.  Training checkpoints every
epoch (resumable); a finished net is reused, so a val-only run can later be confirmed
on test without retraining.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from snn.cifar import load_split
from snn.cifar_ceiling import build_r1prime, train_resumable
from snn.cifar_ladder import (
    READOUT, LadderNet, encode_model, feature_dim, head_accuracy, softmax_delta_readout,
)

torch.set_num_threads(3)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = Path(__file__).resolve().parents[1] / "outputs" / "cifar_ceiling"
OUT.mkdir(parents=True, exist_ok=True)
DATA = os.environ.get("CIFAR_ROOT", "data/cifar-10")
WD = 5e-4
TAU = 0.1


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def save(row: dict) -> None:
    with open(OUT / "results.jsonl", "a") as handle:
        handle.write(json.dumps(row) + "\n")
    log(f"ROW {json.dumps({k: v for k, v in row.items() if k != 'history'})}")


def build(args, xtr) -> torch.nn.Module:
    if args.arm == "r1p":
        return build_r1prime(xtr, args.depth, seed=args.seed, device=DEV, tau=TAU)
    torch.manual_seed(args.seed)
    return LadderNet(args.depth, "cnn")


def run(args, data) -> None:
    (xtr, ytr), (xva, yva), (xte, yte) = data["train"], data["val"], data["test"]
    tag = f"{args.arm}_D{args.depth}_s{args.seed}_lr{args.lr}_e{args.epochs}"
    if (OUT / "results.jsonl").exists():
        for line in open(OUT / "results.jsonl"):
            r = json.loads(line)
            if (r["arm"].startswith({"r1p": "R1prime", "r2": "R2long"}[args.arm])
                    and r["depth"] == args.depth and r["seed"] == args.seed
                    and r["lr"] == args.lr and r["epochs"] == args.epochs
                    and (args.val_only or not r["val_only"])):
                log(f"skip {tag}: row exists")
                return
    ckpt = OUT / f"net_{tag}.pt"
    model = build(args, xtr)
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        model.load_state_dict(state["model"])
        info = state["info"]
        log(f"loaded {ckpt.name}")
    else:
        info = train_resumable(
            model, xtr, ytr, epochs=args.epochs, lr=args.lr, wd=WD, device=DEV,
            seed=args.seed, ckpt=ckpt, log=log,
            eval_fn=lambda: head_accuracy(model, xva, yva, DEV),
        )
        torch.save({"model": model.state_dict(), "info": info}, ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)
    model.to(DEV).eval()
    splits = ["val"] if args.val_only else ["val", "test"]
    ys = {"train": ytr, "val": yva, "test": yte}
    row = {
        "arm": {"r1p": "R1prime_bp_wta_st", "r2": "R2long_cnn"}[args.arm],
        "depth": args.depth, "seed": args.seed, "lr": args.lr, "wd": WD,
        "epochs": args.epochs, "tau": TAU if args.arm == "r1p" else None,
        "precision": "fp32", "val_only": args.val_only,
        "params_net": sum(p.numel() for p in model.parameters()),
        "readout": READOUT, "train_time_s": info["train_time_s"],
        "history": info["history"],
        "head_val": head_accuracy(model, xva, yva, DEV),
    }
    if not args.val_only:
        row["head_test"] = head_accuracy(model, xte, yte, DEV)
    modes = ["if", "analog"] if args.arm == "r1p" else ["analog"]
    dim = feature_dim(args.depth)
    for mode in modes:
        feats, stats = {}, None
        for s, x in (("train", xtr), ("val", xva), ("test", xte)):
            if s in splits or s == "train":
                feats[s], st = encode_model(model, x, mode=mode, device=DEV)
                stats = st if s == "test" or (stats is None and s == "train") else stats
        t = time.time()
        acc = softmax_delta_readout(
            feats["train"].to(DEV), ytr, {s: (feats[s].to(DEV), ys[s]) for s in splits},
            seed=args.seed, device=DEV,
            **{k: READOUT[k] for k in ("epochs", "lr", "eps", "batch")})
        acc["readout_time_s"] = time.time() - t
        row[mode] = {**acc, "stats": stats}
        log(f"{tag} {mode} shared readout {acc}")
        del feats
        if DEV == "mps":
            torch.mps.empty_cache()
    save(row)


def smoke(args, data) -> None:
    xtr, ytr = data["train"]
    model = build(args, xtr)
    ck = OUT / f"smoke_{args.arm}_D{args.depth}.pt"
    res = train_resumable(model, xtr, ytr, epochs=1, lr=1e-3, wd=WD, device=DEV, seed=0,
                          ckpt=ck, log=log, max_steps=30)
    steps_per_epoch = -(-len(xtr) // 128)
    log(f"SMOKE {args.arm} D{args.depth}: {res} -> est epoch "
        f"{res['smoke_s'] / res['smoke_steps'] * steps_per_epoch:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run", "smoke"])
    parser.add_argument("--arm", default="r1p", choices=["r1p", "r2"])
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()
    data = load_split(DATA)
    log(f"data {[(k, tuple(v[0].shape)) for k, v in data.items()]} dev={DEV} args={vars(args)}")
    (run if args.stage == "run" else smoke)(args, data)


if __name__ == "__main__":
    main()
