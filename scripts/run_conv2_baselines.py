"""Tuned backprop references in the experiment-032 protocol (team_conv2_baselines).

Screen (MNIST validation, seed 0, lr x wd grid, plus gradient variant for cnn2_wta):
  --model cnn2 --output outputs/team_conv2_baselines_screen_cnn2.json
Confirm (official test, seeds 0-2, frozen config; same command on Fashion-MNIST):
  --model cnn2 --freeze outputs/team_conv2_baselines_screen_cnn2.json \
      --output outputs/team_conv2_baselines_mnist_cnn2.json

Split: experiment-024/032 split (54,000 train, last 600 per class of the official
training file = 6,000 validation, official 10,000 test).  Test images are loaded
only with --freeze.  Selection reads validation labels only.
Recipe: AdamW, batch 128, cosine decay to 0 over the full run, fixed epoch count,
final-epoch model (no early stopping), no data augmentation.
"""

import argparse
import hashlib
import itertools
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from snn.backprop_baselines import cnn1, cnn2, cnn2_wta, mlp_512, onoff, parameter_count
from snn.mnist import load

EPOCHS = 15
BATCH = 128
LRS = (3e-4, 1e-3, 3e-3)
WDS = (0.0, 5e-2)
MODELS = {
    "mlp_512": (lambda **_: mlp_512(), False),
    "cnn1": (lambda **_: cnn1(), True),
    "cnn2": (lambda **_: cnn2(), True),
    "cnn2_wta": (lambda grad="hard", **_: cnn2_wta(grad=grad), True),
}


def split(data: Path):
    images, labels = load(data, train=True)
    x = images.to(torch.float32) / 255
    validation_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[validation_ids] = False
    return x[mask], labels[mask], x[validation_ids], labels[validation_ids]


def prepare(x, conv):
    return torch.cat([onoff(b) for b in x.split(4096)]) if conv else x


@torch.no_grad()
def evaluate(model, x, y, device):
    model.eval()
    correct, loss = 0, 0.0
    for xb, yb in zip(x.split(1000), y.split(1000), strict=True):
        out = model(xb.to(device)).float()
        loss += float(cross_entropy(out, yb.to(device), reduction="sum"))
        correct += int((out.argmax(1) == yb.to(device)).sum())
    return correct / len(y), loss / len(y)


def train(name, x, y, ex, ey, *, lr, wd, seed, device, epochs, grad="hard", log=None):
    torch.manual_seed(seed)
    factory, _ = MODELS[name]
    model = factory(grad=grad).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(x) / BATCH)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = torch.Generator().manual_seed(seed)
    xd, yd = x.to(device), y.to(device)
    start = time.perf_counter()
    history = []
    for epoch in range(epochs):
        model.train()
        total, seen, correct = 0.0, 0, 0
        for ids in torch.randperm(len(x), generator=generator).split(BATCH):
            ids = ids.to(device)
            out = model(xd[ids])
            loss = cross_entropy(out, yd[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(ids)
            correct += int((out.argmax(1) == yd[ids]).sum())
            seen += len(ids)
        row = {"epoch": epoch + 1, "train_loss": total / seen, "train_acc": correct / seen,
               "finite": math.isfinite(total)}
        history.append(row)
        if log:
            log(row)
        if not math.isfinite(total):
            break
    accuracy, eval_loss = evaluate(model, ex, ey, device)
    return {
        "lr": lr, "weight_decay": wd, "grad": grad, "seed": seed, "epochs": epochs,
        "accuracy": accuracy, "eval_loss": eval_loss, "params": parameter_count(model),
        "seconds": time.perf_counter() - start, "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--lrs", type=float, nargs="+", default=list(LRS))
    parser.add_argument("--wds", type=float, nargs="+", default=list(WDS))
    parser.add_argument("--grads", nargs="+", default=["hard"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--train-limit", type=int, help="timing smoke only")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    _, conv = MODELS[args.model]
    x, y, vx, vy = split(args.data)
    if args.train_limit:
        x, y = x[: args.train_limit], y[: args.train_limit]
    sources = [Path(__file__), Path(__file__).parents[1] / "src/snn/backprop_baselines.py",
               Path(__file__).parents[1] / "src/snn/conv_competitive.py"]
    report = {
        "model": args.model, "torch": torch.__version__, "python": platform.python_version(),
        "device": args.device, "data": str(args.data), "train_count": len(x),
        "validation_count": len(vx), "batch": BATCH, "optimizer": "AdamW",
        "schedule": "cosine to 0 per step over the run", "augmentation": "none",
        "input": "ON/OFF LCN probabilities, gain 3 (analog)" if conv else "raw pixels [0,1]",
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "dataset_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(args.data.glob("*.gz"))},
    }

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    def log(row):
        print(json.dumps(row), flush=True)

    x = prepare(x, conv)
    if args.freeze:
        frozen = json.loads(args.freeze.read_text())["frozen"]
        if json.loads(args.freeze.read_text())["model"] != args.model:
            raise ValueError("freeze file is for a different model")
        report["frozen"] = frozen
        report["freeze_sha256"] = hashlib.sha256(args.freeze.read_bytes()).hexdigest()
        images, ey = load(args.data, train=False)
        ex = prepare(images.to(torch.float32) / 255, conv)
        report["evaluation"] = "test"
        rows = []
        for seed in args.seeds:
            row = train(args.model, x, y, ex, ey, lr=frozen["lr"], wd=frozen["weight_decay"],
                        grad=frozen["grad"], epochs=frozen["epochs"], seed=seed,
                        device=args.device, log=log)
            print(json.dumps({"seed": seed, "test_accuracy": row["accuracy"]}), flush=True)
            rows.append(row)
            report["seed_results"] = rows
            accs = torch.tensor([r["accuracy"] for r in rows], dtype=torch.float64) * 100
            report["test_mean"] = float(accs.mean())
            report["test_sd"] = float(accs.std()) if len(accs) > 1 else 0.0
            save()
        return

    ex, ey = prepare(vx, conv), vy
    report["evaluation"] = "validation"
    rows = []
    for grad, lr, wd in itertools.product(args.grads, args.lrs, args.wds):
        row = train(args.model, x, y, ex, ey, lr=lr, wd=wd, grad=grad, seed=0,
                    epochs=args.epochs, device=args.device)
        print(json.dumps({k: v for k, v in row.items() if k != "history"}), flush=True)
        rows.append(row)
        report["screen"] = rows
        save()
    finite = [r for r in rows if all(h["finite"] for h in r["history"])]
    best = max(finite, key=lambda r: r["accuracy"])
    report["frozen"] = {k: best[k] for k in ("lr", "weight_decay", "grad", "epochs")}
    report["frozen"]["validation_accuracy"] = best["accuracy"]
    save()


if __name__ == "__main__":
    main()
