"""Runner for docs/experiments/team_cifar_standard_layer_local.md (resumable).

  PYTHONPATH=src python scripts/run_std_ladder.py run --arm kp_std --depth 4 --seed 0 \
      --mode analog --eta 0.1 --epochs 2 [--test] --tag NAME
  PYTHONPATH=src python scripts/run_std_ladder.py r2 --ckpt PATH --depth D --tag NAME
  PYTHONPATH=src python scripts/run_std_ladder.py oldkp --depth 4 --seed 0 --tag NAME

Every run writes outputs/std_ladder/results/<tag>.json (rows appended as they finish;
``"done": true`` at the end -> the run is skipped when re-launched) and checkpoints the
trained layers after every layer to outputs/std_ladder/weights/<tag>.pt (resumed).
Readouts per depth: (a) the shared softmax-delta readout (unchanged) and (b) the
logistic probe (``snn.linear_probe``), both fit on the full 45k train split.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from snn import cifar
from snn.cifar_ladder import READOUT, LadderNet, encode_local, encode_model, softmax_delta_readout
from snn.linear_probe import RECIPE, logistic_probe
from snn.local_ladder import LocalConfig, build_ladder
from snn.local_std import StdConfig, build_std_ladder, encode_std

OUT = Path("outputs/std_ladder")


def log(msg: str) -> None:
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "progress.log", "a") as handle:
        handle.write(line + "\n")


def readouts(ftr, ty, fva, vy, fte, tey, widths, shared_depths, probe_depths, dev, seed,
             base: dict, results: dict, path: Path):
    col = 0
    for d, width in enumerate(widths, start=1):
        col += width
        if d not in shared_depths and d not in probe_depths:
            continue
        evals = {"val": (fva[:, :col], vy)}
        if fte is not None:
            evals["test"] = (fte[:, :col], tey)
        row = {**base, "depth": d, "features": col}
        if d in shared_depths:
            t = time.time()
            row["shared"] = softmax_delta_readout(
                ftr[:, :col], ty, evals, seed=seed, device=dev, epochs=READOUT["epochs"],
                lr=READOUT["lr"], eps=READOUT["eps"], batch=READOUT["batch"])
            row["shared"]["seconds"] = time.time() - t
        if d in probe_depths:
            row["logreg"] = logistic_probe(ftr[:, :col], ty, evals, device=dev)
        results["rows"].append(row)
        path.write_text(json.dumps(results, indent=1))
        brief = {k: row[k] for k in ("depth",) if k in row}
        for key in ("shared", "logreg"):
            if key in row:
                brief[key] = {k: row[key][k] for k in ("val", "test", "train", "lam")
                              if k in row[key]}
        log(f"{base.get('tag')} {json.dumps(brief)}")


def setup(args):
    torch.set_num_threads(3)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    path = OUT / "results" / f"{args.tag}.json"
    if path.exists() and json.loads(path.read_text()).get("done"):
        log(f"{args.tag} already done; skip")
        return None
    data = cifar.load_split(Path("data/cifar-10"))
    return dev, path, data


def depth_list(text: str, depth: int) -> set[int]:
    return {int(v) for v in text.split(",") if v and int(v) <= depth}


def cmd_run(args):
    got = setup(args)
    if got is None:
        return
    dev, path, data = got
    (tr, ty), (va, vy), (te, tey) = data["train"], data["val"], data["test"]
    cfg = StdConfig(mode=args.mode, eta=args.eta, epochs=args.epochs, device=dev)
    wpath = OUT / "weights" / f"{args.tag}.pt"
    resume = torch.load(wpath, weights_only=False)["layers"] if wpath.exists() else None
    if resume:
        log(f"{args.tag} resuming with {len(resume)} trained layer(s)")

    def on_layer(states, infos):
        torch.save({"layers": states, "config": asdict(cfg), "args": vars(args)},
                   wpath.with_suffix(".tmp"))
        wpath.with_suffix(".tmp").replace(wpath)
        log(f"{args.tag} layer {len(states)} done: {json.dumps(infos[-1])}")

    t0 = time.time()
    log(f"{args.tag} start {vars(args)}")
    layers, infos = build_std_ladder(tr, ty, cfg, arm=args.arm, depth=args.depth,
                                     seed=args.seed, resume=resume, on_layer=on_layer)
    train_s = time.time() - t0
    results = {"config": asdict(cfg), "args": vars(args), "readout_shared": READOUT,
               "probe": RECIPE, "layer_info": infos, "build_seconds_this_launch": train_s,
               "rows": []}
    t1 = time.time()
    ftr = encode_std(tr, layers, cfg, mode=args.mode)
    fva = encode_std(va, layers, cfg, mode=args.mode)
    fte = encode_std(te, layers, cfg, mode=args.mode) if args.test else None
    results["encode_seconds"] = time.time() - t1
    widths = [v.w.shape[0] * min(4, 32 // 2 ** (i + 1)) ** 2 for i, v in enumerate(layers)]
    base = {"tag": args.tag, "arm": args.arm, "seed": args.seed, "mode": args.mode,
            "eta": args.eta, "epochs": args.epochs}
    readouts(ftr, ty, fva, vy, fte if args.test else None, tey, widths,
             depth_list(args.shared_depths, args.depth), depth_list(args.probe_depths, args.depth),
             dev, args.seed, base, results, path)
    results["done"] = True
    path.write_text(json.dumps(results, indent=1))
    log(f"{args.tag} done")


def cmd_r2(args):
    """Probe a saved R2-long checkpoint (analog; BN in eval mode) with both readouts."""
    got = setup(args)
    if got is None:
        return
    dev, path, data = got
    (tr, ty), (va, vy), (te, tey) = data["train"], data["val"], data["test"]
    model = LadderNet(args.depth, "cnn")
    model.load_state_dict(torch.load(args.ckpt, weights_only=False)["model"])
    log(f"{args.tag} encoding {args.ckpt}")
    ftr = encode_model(model, tr, mode="analog", device=dev)[0]
    fva = encode_model(model, va, mode="analog", device=dev)[0]
    fte = encode_model(model, te, mode="analog", device=dev)[0]
    widths = [256 * min(4, 32 // 2 ** (i + 1)) ** 2 for i in range(args.depth)]
    results = {"args": vars(args), "readout_shared": READOUT, "probe": RECIPE, "rows": []}
    base = {"tag": args.tag, "arm": "R2long_cnn", "seed": args.seed, "mode": "analog"}
    readouts(ftr, ty, fva, vy, fte, tey, widths, {args.depth}, {args.depth}, dev, args.seed,
             base, results, path)
    results["done"] = True
    path.write_text(json.dumps(results, indent=1))


def cmd_oldkp(args):
    """Re-run the old cosine-top-k KP ladder at its frozen setting (eta 0.1, IF T=4,
    2 epochs/layer), saving weights, to probe it with the logistic probe."""
    got = setup(args)
    if got is None:
        return
    dev, path, data = got
    (tr, ty), (va, vy), (te, tey) = data["train"], data["val"], data["test"]
    cfg = LocalConfig(mode="if", eta=0.1, exact_lr=0.003, epochs=2, device=dev)
    wpath = OUT / "weights" / f"{args.tag}.pt"
    if wpath.exists():
        weights = torch.load(wpath, weights_only=False)["weights"]
        infos = []
    else:
        log(f"{args.tag} training old KP ladder")
        weights, infos = build_ladder(tr, ty, cfg, arm="kp", depth=args.depth, seed=args.seed)
        torch.save({"weights": weights, "infos": infos, "config": asdict(cfg)}, wpath)
    ftr = encode_local(tr, weights, mode="if", device=dev)[0]
    fva = encode_local(va, weights, mode="if", device=dev)[0]
    fte = encode_local(te, weights, mode="if", device=dev)[0]
    widths = [256 * min(4, 32 // 2 ** (i + 1)) ** 2 for i in range(args.depth)]
    results = {"args": vars(args), "config": asdict(cfg), "readout_shared": READOUT,
               "probe": RECIPE, "layer_info": infos, "rows": []}
    base = {"tag": args.tag, "arm": "kp_cosine_old", "seed": args.seed, "mode": "if"}
    readouts(ftr, ty, fva, vy, fte, tey, widths, depth_list(args.shared_depths, args.depth),
             depth_list(args.probe_depths, args.depth), dev, args.seed, base, results, path)
    results["done"] = True
    path.write_text(json.dumps(results, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "r2", "oldkp"])
    p.add_argument("--arm", default="kp_std")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", default="analog")
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--test", action="store_true")
    p.add_argument("--shared-depths", default="1,2,3,4")
    p.add_argument("--probe-depths", default="2,4")
    p.add_argument("--ckpt", default="")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": cmd_run, "r2": cmd_r2, "oldkp": cmd_oldkp}[a.cmd](a)


if __name__ == "__main__":
    main()
