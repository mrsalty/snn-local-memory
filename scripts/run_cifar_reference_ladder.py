"""Team CIFAR-10 reference ladder runner (see docs/experiments/team_cifar_reference_ladder.md).

Stages (each appends JSON rows to outputs/cifar_ref/results.jsonl):
  bp     --kind wta|cnn --depth D --seed S --lr LR --wd WD [--val-only]
  local  --rule random|sampled|instar --seed S [--modes analog,if]
"""

import argparse
import json
import time
from pathlib import Path

import torch

from snn.cifar import load_split
from snn.cifar_ladder import (
    READOUT, LadderNet, encode_local, encode_model, feature_dim, head_accuracy,
    learn_layer, softmax_delta_readout, train_backprop,
)

torch.set_num_threads(3)
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "cifar_ref"
OUT.mkdir(parents=True, exist_ok=True)
EPOCHS = 4


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def save(row: dict) -> None:
    with open(OUT / "results.jsonl", "a") as handle:
        handle.write(json.dumps(row) + "\n")
    log(f"ROW {json.dumps({k: v for k, v in row.items() if k != 'history'})}")


def readout(feats: dict, ys: dict, seed: int, dim: int, splits) -> dict:
    tr = feats["train"][:, :dim].to(DEV)
    evals = {s: (feats[s][:, :dim].to(DEV), ys[s]) for s in splits}
    t = time.time()
    acc = softmax_delta_readout(tr, ys["train"], evals, seed=seed, device=DEV, **{
        k: READOUT[k] for k in ("epochs", "lr", "eps", "batch")})
    acc["readout_time_s"] = time.time() - t
    return acc


def run_bp(args, data) -> None:
    (xtr, ytr), (xva, yva), (xte, yte) = data["train"], data["val"], data["test"]
    torch.manual_seed(args.seed)
    model = LadderNet(args.depth, args.kind)
    params = sum(p.numel() for p in model.parameters())
    tag = f"{args.kind}_D{args.depth}_s{args.seed}_lr{args.lr}_wd{args.wd}"
    ckpt = OUT / f"bp_{tag}.pt"
    if ckpt.exists():
        state = torch.load(ckpt)
        model.load_state_dict(state["model"])
        info = state["info"]
        log(f"loaded {ckpt.name}")
    else:
        info = train_backprop(
            model, xtr, ytr, epochs=EPOCHS, lr=args.lr, wd=args.wd, device=DEV,
            seed=args.seed, log=log,
            eval_fn=lambda: head_accuracy(model, xva, yva, DEV),
        )
        torch.save({"model": model.state_dict(), "info": info}, ckpt)
    model.to(DEV).eval()
    splits = ["val"] if args.val_only else ["val", "test"]
    ys = {"train": ytr, "val": yva, "test": yte}
    row = {
        "arm": "R1_bp_wta" if args.kind == "wta" else "R2_cnn", "depth": args.depth,
        "seed": args.seed, "lr": args.lr, "wd": args.wd, "epochs": EPOCHS,
        "params_net": params, "readout_params": feature_dim(args.depth) * 10,
        "train_time_s": info["train_time_s"], "history": info["history"],
        "head_val": head_accuracy(model, xva, yva, DEV),
    }
    if not args.val_only:
        row["head_test"] = head_accuracy(model, xte, yte, DEV)
    modes = args.modes.split(",") if args.kind == "wta" else ["analog"]
    for mode in modes:
        feats, stats = {}, None
        for s, x in (("train", xtr), ("val", xva), ("test", xte)):
            if s in splits or s == "train":
                feats[s], st = encode_model(model, x, mode=mode, device=DEV)
                stats = st if s == "train" else stats
        acc = readout(feats, ys, args.seed, feature_dim(args.depth), splits)
        row[mode] = {**acc, "stats_train": stats}
        del feats
    save(row)


def run_local(args, data) -> None:
    (xtr, ytr), (xva, yva), (xte, yte) = data["train"], data["val"], data["test"]
    t0 = time.time()
    weights, learn_stats = [], []
    for layer in range(4):
        w, st = learn_layer(xtr, weights, layer, rule=args.rule, device=DEV, seed=args.seed)
        weights.append(w)
        learn_stats.append(st)
        log(f"{args.rule} s{args.seed} layer {layer + 1}: {st}")
    learn_time = time.time() - t0
    torch.save(weights, OUT / f"local_{args.rule}_s{args.seed}.pt")
    ys = {"train": ytr, "val": yva, "test": yte}
    for mode in args.modes.split(","):
        t1 = time.time()
        feats, stats = {}, {}
        for s, x in (("train", xtr), ("val", xva), ("test", xte)):
            feats[s], stats[s] = encode_local(x, weights, mode=mode, device=DEV)
        encode_time = time.time() - t1
        for depth in range(1, 5):
            dim = feature_dim(depth)
            acc = readout(feats, ys, args.seed, dim, ["val", "test"])
            st = stats["test"]
            row = {
                "arm": {"random": "R3_random", "sampled": "R3_sampled",
                        "instar": "R4_instar"}[args.rule],
                "depth": depth, "seed": args.seed, "mode": mode,
                "params_net": sum(int(w.numel()) for w in weights[:depth]),
                "readout_params": dim * 10,
                "learn_time_all4_s": learn_time, "encode_time_all_splits_s": encode_time,
                "learn_stats": learn_stats[:depth],
                mode: {**acc, "stats_test": {
                    "input_spikes_per_image": st["input_spikes_per_image"],
                    "layer_spikes_per_image": st["layer_spikes_per_image"][:depth],
                    "feature_spikes_per_image": sum(st["layer_spikes_per_image"][:depth]),
                    "synaptic_events_per_image":
                        sum(st["synaptic_events_per_image_by_layer"][:depth]),
                }},
            }
            save(row)
        del feats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["bp", "local"])
    parser.add_argument("--kind", default="wta")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--rule", default="sampled")
    parser.add_argument("--modes", default="analog,if")
    args = parser.parse_args()
    data = load_split()
    log(f"data {[ (k, tuple(v[0].shape)) for k, v in data.items()]} dev={DEV}")
    (run_bp if args.stage == "bp" else run_local)(args, data)


if __name__ == "__main__":
    main()
