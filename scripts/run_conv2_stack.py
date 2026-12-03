"""Team conv2 stack: second winner-only conv-competitive layer on frozen 032 layer 1.

Screen (MNIST validation, seed 0):
  --output outputs/conv2_screen.json
Confirm (test, seeds 0-2, frozen config; same command for Fashion-MNIST):
  --freeze outputs/conv2_screen.json --part spike  --output outputs/conv2_mnist_spike.json
  --freeze outputs/conv2_screen.json --part analog --output outputs/conv2_mnist_analog.json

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

from snn.conv2_stack import encode_stack, learn_layer2, random_layer2
from snn.conv_competitive import learn_dictionary, nlms_readout, standardise
from snn.mnist import load

# Layer 1: the 032b frozen configuration (outputs/032b_screen.json), unchanged.
GAIN, STEPS, DECAY = 3.0, 8, 0.8
K1, KW1, L1_POOL = 128, 4, 7
L1_PATCHES, L1_PASSES = 1_000_000, 2
# Layer 2 (predeclared in docs/experiments/team_conv2_stack.md).
L2_PASSES, L2_IMAGES, L2_PER_IMAGE = 2, 20_000, 50
SCREEN = {"widths": (128, 256), "winners": (4, 8), "grids": (2, 4)}
READOUT = dict(lr=32.0, softmax=True)  # the 032b softmax delta rule


def split(data: Path):
    images, labels = load(data, train=True)
    x = images.to(torch.float32) / 255
    validation_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[validation_ids] = False
    return x[mask], labels[mask], x[validation_ids], labels[validation_ids]


def fit_eval(train_h, y, eval_h, ey, *, seed, shuffled=False):
    start = time.perf_counter()
    train_h, eval_h = standardise(train_h.float(), eval_h.float())
    labels = y
    if shuffled:
        labels = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))]
    weights = nlms_readout(train_h, labels, seed=seed, **READOUT)
    train_acc = float(((train_h @ weights).argmax(1) == labels).double().mean())
    acc = float(((eval_h @ weights).argmax(1) == ey).double().mean())
    return {"acc": acc, "train_acc": train_acc, "seconds": time.perf_counter() - start}


def layer1(train, seed, device, analog=False):
    start = time.perf_counter()
    w1, stats = learn_dictionary(
        train, width=K1, patches=L1_PATCHES, passes=L1_PASSES, steps=STEPS, decay=DECAY,
        gain=GAIN, seed=seed, device=device, analog=analog,
    )
    stats["seconds"] = time.perf_counter() - start
    return w1.cpu(), stats


def layer2(train, w1, width, seed, device, passes=L2_PASSES, analog=False):
    start = time.perf_counter()
    w2, stats = learn_layer2(
        train, w1, width=width, k1=KW1, passes=passes, images_per_pass=L2_IMAGES,
        patches_per_image=L2_PER_IMAGE, steps=STEPS, decay=DECAY, gain=GAIN, seed=seed,
        device=device, analog=analog,
    )
    stats["seconds"] = time.perf_counter() - start
    return w2, stats


def features(train, evaluation, w1, layer2s, *, k2s, grids, seed, device, analog=False):
    start = time.perf_counter()
    common = dict(k1=KW1, k2s=k2s, grids=grids, l1_pool=L1_POOL, steps=STEPS, decay=DECAY,
                  gain=GAIN, device=device, analog=analog)
    tl1, tl2, _ = encode_stack(train, w1, layer2s, seed=10 + seed, **common)
    el1, el2, stats = encode_stack(evaluation, w1, layer2s, seed=20 + seed, **common)
    return tl1, tl2, el1, el2, stats.summary(K1), time.perf_counter() - start


def slim(stats):
    """Drop long usage lists from printed lines."""
    return {k: ({kk: vv for kk, vv in v.items() if kk != "usage_sorted"}
                if isinstance(v, dict) else v) for k, v in stats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--part", choices=("spike", "analog"), default="spike")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--limit", type=int, help="timing smoke run: first N train images")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    train, y, validation, vy = split(args.data)
    if args.limit:
        train, y = train[: args.limit], y[: args.limit]
    root = Path(__file__).parents[1]
    sources = [Path(__file__), root / "src/snn/conv2_stack.py", root / "src/snn/conv_competitive.py"]
    report = {
        "torch": torch.__version__, "python": platform.python_version(),
        "device": args.device, "data": str(args.data), "part": args.part,
        "train_count": len(train), "validation_count": len(validation),
        "constants": {
            "gain": GAIN, "steps": STEPS, "decay": DECAY, "k1_width": K1, "k1_winners": KW1,
            "l1_pool": L1_POOL, "l1_patches": L1_PATCHES, "l1_passes": L1_PASSES,
            "l2_passes": L2_PASSES, "l2_images_per_pass": L2_IMAGES,
            "l2_patches_per_image": L2_PER_IMAGE, "l2_pre_pool": 2, "l2_patch": 3,
            "readout": READOUT, "readout_schedule": "20 epochs, batch 128, eps 1",
            "primary": "concat [layer1 | layer2]",
        },
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "dataset_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(args.data.glob("*.gz"))},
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

    if not config:  # ------------------------------------------------ screen
        seed = 0
        w1, l1_stats = layer1(train, seed, args.device)
        report["layer1_dictionary"] = l1_stats
        print(json.dumps({"layer1": l1_stats}), flush=True)
        rows = []
        for width in SCREEN["widths"]:
            w2, l2_stats = layer2(train, w1, width, seed, args.device)
            print(json.dumps({"width": width, "layer2": {k: v for k, v in l2_stats.items()
                                                         if k != "win_histogram"}}), flush=True)
            tl1, tl2, el1, el2, stats, seconds = features(
                train, evaluation, w1, {"learned": w2}, k2s=SCREEN["winners"],
                grids=SCREEN["grids"], seed=seed, device=args.device,
            )
            if "layer1_only" not in report:
                report["layer1_only"] = fit_eval(tl1, y, el1, vy, seed=seed)
                print(json.dumps({"layer1_only": report["layer1_only"]}), flush=True)
            for k2 in SCREEN["winners"]:
                for grid in SCREEN["grids"]:
                    t2, e2 = tl2[("learned", k2, grid)], el2[("learned", k2, grid)]
                    row = {
                        "width": width, "winners": k2, "grid": grid,
                        "l2_dim": t2.shape[1], "concat_dim": t2.shape[1] + tl1.shape[1],
                        "concat": fit_eval(torch.cat([tl1, t2], 1), y,
                                           torch.cat([el1, e2], 1), vy, seed=seed),
                        "layer2_only": fit_eval(t2, y, e2, vy, seed=seed),
                        "encode_seconds": seconds,
                    }
                    print(json.dumps(row), flush=True)
                    row["activity"] = stats
                    row["layer2_dictionary"] = l2_stats
                    rows.append(row)
            report["screen"] = rows
            save()
            del tl1, tl2, el1, el2
        best = max(rows, key=lambda r: (r["concat"]["acc"], -r["concat_dim"]))
        ties = [r for r in rows if r["concat"]["acc"] >= best["concat"]["acc"] - 0.0005]
        best = min(ties, key=lambda r: r["concat_dim"])
        report["frozen"] = {k: best[k] for k in ("width", "winners", "grid")}
        report["frozen"]["validation_concat"] = best["concat"]["acc"]
        report["frozen"]["rule"] = "max concat val acc; ties within 0.05 pt -> fewer features"
        save()
        print(json.dumps({"frozen": report["frozen"]}), flush=True)
        return

    width, k2, grid = config["width"], config["winners"], config["grid"]
    analog = args.part == "analog"
    rows = []
    for seed in args.seeds:
        row = {"seed": seed}
        w1, row["layer1_dictionary"] = layer1(train, seed, args.device, analog=analog)
        learned, row["layer2_dictionary"] = layer2(train, w1, width, seed, args.device,
                                                   analog=analog)
        dicts = {"learned": learned}
        if not analog:
            dicts["sampled"], _ = layer2(train, w1, width, seed, args.device, passes=0)
            dicts["random"] = random_layer2(width, K1, seed=seed)
        tl1, tl2, el1, el2, stats, seconds = features(
            train, evaluation, w1, dicts, k2s=(k2,), grids=(grid,), seed=seed,
            device=args.device, analog=analog,
        )
        row["activity"], row["encode_seconds"] = stats, seconds
        row["layer1_only"] = fit_eval(tl1, y, el1, ey, seed=seed)
        for name in dicts:
            t2, e2 = tl2[(name, k2, grid)], el2[(name, k2, grid)]
            row[f"{name}_concat"] = fit_eval(torch.cat([tl1, t2], 1), y,
                                             torch.cat([el1, e2], 1), ey, seed=seed)
            row[f"{name}_layer2_only"] = fit_eval(t2, y, e2, ey, seed=seed)
            if name == "learned" and not analog:
                row["shuffled_labels_concat"] = fit_eval(
                    torch.cat([tl1, t2], 1), y, torch.cat([el1, e2], 1), ey, seed=seed,
                    shuffled=True,
                )
        print(json.dumps({k: (v["acc"] if isinstance(v, dict) and "acc" in v else None)
                          for k, v in row.items() if k != "seed"} | {"seed": seed}), flush=True)
        rows.append(row)
        report["seed_results"] = rows
        save()
        del tl1, tl2, el1, el2


if __name__ == "__main__":
    main()
