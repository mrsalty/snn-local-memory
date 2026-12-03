"""Experiment 032: convolutional spike-trace competitive patch features.

Screen (MNIST validation, seed 0):
  --output outputs/032_screen.json
Confirm (test, seeds 0-2, frozen config, same command for Fashion-MNIST):
  --freeze outputs/032_screen.json --output outputs/032_mnist_confirm.json
Backprop references (same split, Adam 20 epochs):
  --baselines --output outputs/032_mnist_baselines.json [--freeze ...]

Split: the experiment-024 split (54,000 train, last 600 per class of the official
training file as 6,000 validation, official 10,000 test).  Test images are loaded
only with --freeze.  Model selection never reads test labels.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from snn.conv_competitive import (
    encode,
    learn_dictionary,
    nlms_readout,
    onoff_probabilities,
    random_filters,
    standardise,
)
from snn.mnist import load

GAIN = 3.0  # fixed before the screen from MNIST-train input statistics (see doc)
STEPS = 8
DECAY = 0.8
PATCHES = 1_000_000
PASSES = 2
POOLS = {14: "2x2", 7: "4x4"}
# 032: predeclared NLMS.  032b (one diagnostic-driven iteration): softmax delta rule.
READOUTS = {"nlms": dict(lr=0.5), "softmax_delta": dict(lr=32.0, softmax=True)}


def split(data: Path):
    images, labels = load(data, train=True)
    x = images.to(torch.float32) / 255
    validation_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[validation_ids] = False
    return x[mask], labels[mask], x[validation_ids], labels[validation_ids]


def accuracy(h, readout, labels):
    return float(((h @ readout).argmax(1) == labels).double().mean())


def fit_eval(train_h, y, eval_h, ey, *, seed, readout="nlms", shuffled=False):
    train_h, eval_h = standardise(train_h, eval_h)
    labels = y
    if shuffled:
        labels = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))]
    weights = nlms_readout(train_h, labels, seed=seed, **READOUTS[readout])
    return accuracy(eval_h, weights, ey)


def features(weights, train, evaluation, *, winners, pools, seed, device):
    start = time.perf_counter()
    common = dict(winners=winners, pools=pools, steps=STEPS, decay=DECAY, gain=GAIN, device=device)
    th, _ = encode(train, weights, seed=10 + seed, **common)
    eh, stats = encode(evaluation, weights, seed=20 + seed, **common)
    return th, eh, stats.summary(len(weights), STEPS), time.perf_counter() - start


def dictionary(train, width, seed, device, passes=PASSES):
    start = time.perf_counter()
    weights, stats = learn_dictionary(
        train, width=width, patches=PATCHES, passes=passes, steps=STEPS, decay=DECAY,
        gain=GAIN, seed=seed, device=device,
    )
    stats["seconds"] = time.perf_counter() - start
    return weights, stats


# ---------------------------------------------------------------- backprop refs
def train_backprop(model, x, y, test, *, seed, device, epochs=20):
    torch.manual_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(x), generator=generator).split(256):
            optimizer.zero_grad()
            loss = cross_entropy(model(x[ids].to(device)), y[ids].to(device))
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b.to(device)).cpu() for b in test.split(1000)])


class OnOff(torch.nn.Module):
    def forward(self, x):
        return onoff_probabilities(x.squeeze(1), gain=GAIN)


def matched_cnn(width, pool):
    """Same width/patch/pool/readout as the local model, trained end to end."""
    grid = 28 // pool
    return torch.nn.Sequential(
        OnOff(),
        torch.nn.Conv2d(2, width, 5, padding=2),
        torch.nn.ReLU(),
        torch.nn.AvgPool2d(pool),
        torch.nn.Flatten(),
        torch.nn.Linear(width * grid * grid, 10),
    )


def small_cnn():
    return torch.nn.Sequential(
        torch.nn.Conv2d(1, 32, 5, padding=2), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(32, 64, 5, padding=2), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        torch.nn.Flatten(), torch.nn.Linear(64 * 49, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 10),
    )


def mlp():
    return torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(784, 512), torch.nn.ReLU(), torch.nn.Linear(512, 10)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--readout", choices=tuple(READOUTS), default="nlms",
                        help="screen only; confirm uses the frozen readout")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, y, validation, vy = split(args.data)
    sources = [Path(__file__), Path(__file__).parents[1] / "src/snn/conv_competitive.py"]
    report = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": args.device,
        "data": str(args.data),
        "train_count": len(train),
        "validation_count": len(validation),
        "constants": {"gain": GAIN, "steps": STEPS, "decay": DECAY, "patches": PATCHES,
                      "passes": PASSES, "readouts": READOUTS,
                      "readout_schedule": "20 epochs, batch 128, eps 1"},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "dataset_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(args.data.glob("*.gz"))
        },
    }

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    if args.freeze:
        config = json.loads(args.freeze.read_text())["frozen"]
        report["frozen"] = config
        report["freeze_sha256"] = hashlib.sha256(args.freeze.read_bytes()).hexdigest()
        images, test_y = load(args.data, train=False)
        evaluation, ey = images.to(torch.float32) / 255, test_y
        report["evaluation"] = "test"
    else:
        config = None
        evaluation, ey = validation, vy
        report["evaluation"] = "validation"
    report["evaluation_count"] = len(evaluation)

    if args.baselines:
        width, pool = (config["width"], config["pool"]) if config else (128, 14)
        rows = []
        for seed in args.seeds:
            row = {"seed": seed}
            for name, factory in (
                ("mlp_512", mlp),
                (f"matched_cnn_K{width}_pool{pool}", lambda: matched_cnn(width, pool)),
                ("small_cnn_32_64_128", small_cnn),
            ):
                start = time.perf_counter()
                scores = train_backprop(
                    factory(), train[:, None], y, evaluation[:, None], seed=seed,
                    device=args.device,
                )
                row[name] = float((scores.argmax(1) == ey).double().mean())
                row[name + "_seconds"] = time.perf_counter() - start
                print(json.dumps({name: row[name], "seed": seed}), flush=True)
            rows.append(row)
            report["seed_results"] = rows
            save()
        return

    if not config:
        rows = []
        for width in (64, 128):
            weights, dict_stats = dictionary(train, width, 0, args.device)
            print(json.dumps({"width": width, "dictionary": dict_stats}), flush=True)
            for winners in (4, 16):
                th, vh, stats, seconds = features(
                    weights, train, validation, winners=winners, pools=tuple(POOLS),
                    seed=0, device=args.device,
                )
                for pool, name in POOLS.items():
                    row = {
                        "width": width, "winners": winners, "pool": pool, "grid": name,
                        "feature_dim": th[pool].shape[1],
                        "readout": args.readout,
                        "validation_accuracy": fit_eval(
                            th[pool], y, vh[pool], vy, seed=0, readout=args.readout
                        ),
                        "encode_seconds": seconds, "activity": stats,
                        "dictionary": dict_stats,
                    }
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items()
                                      if k not in ("activity", "dictionary")}), flush=True)
                report["screen"] = rows
                save()
        best = max(rows, key=lambda r: r["validation_accuracy"])
        report["frozen"] = {
            k: best[k] for k in ("width", "winners", "pool", "grid", "readout")
        }
        report["frozen"]["validation_accuracy"] = best["validation_accuracy"]
        save()
        return

    width, winners, pool = config["width"], config["winners"], config["pool"]
    frozen_readout = config.get("readout", "nlms")
    rows = []
    for seed in args.seeds:
        row = {"seed": seed}
        learned, dict_stats = dictionary(train, width, seed, args.device)
        sampled, _ = dictionary(train, width, seed, args.device, passes=0)
        row["dictionary"] = dict_stats
        for name, weights in (
            ("learned", learned),
            ("sampled_patches", sampled),
            ("random_gaussian", random_filters(width, seed=seed)),
        ):
            th, eh, stats, seconds = features(
                weights, train, evaluation, winners=winners, pools=(pool,), seed=seed,
                device=args.device,
            )
            for readout in READOUTS:
                suffix = "" if readout == frozen_readout else f"_{readout}"
                row[name + suffix] = fit_eval(th[pool], y, eh[pool], ey, seed=seed,
                                              readout=readout)
            row[name + "_activity"] = stats
            row[name + "_encode_seconds"] = seconds
            if name == "learned":
                row["shuffled_labels"] = fit_eval(
                    th[pool], y, eh[pool], ey, seed=seed, readout=frozen_readout,
                    shuffled=True,
                )
            print(json.dumps({"seed": seed, name: row[name]}), flush=True)
        rows.append(row)
        report["seed_results"] = rows
        save()


if __name__ == "__main__":
    main()
