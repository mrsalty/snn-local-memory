"""Runner for docs/experiments/team_cifar_joint_local.md (step 2B, resumable).

  PYTHONPATH=src python scripts/run_joint_local.py joint  --arm kp --seed 0 --eta 0.03 \
      --epochs 20 [--test] --tag NAME
  PYTHONPATH=src python scripts/run_joint_local.py greedy --arm kp --seed 0 --eta 0.03 \
      --epochs 20 --test --tag NAME
  PYTHONPATH=src python scripts/run_joint_local.py std    --weights PATH --tag NAME
  PYTHONPATH=src python scripts/run_joint_local.py r2     --ckpt PATH --depth D --tag NAME
  PYTHONPATH=src python scripts/run_joint_local.py smoke  --batches 20

Every run writes outputs/joint_local/results/<tag>.json (rows appended; ``"done": true``
at the end -> skipped when re-launched); training state is checkpointed every epoch to
outputs/joint_local/weights/<tag>.pt and resumed; final calibrated layers go to
outputs/joint_local/weights/<tag>_final.pt.  Mode is IF (T=4) throughout.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from snn import cifar
from snn.cifar_ladder import READOUT, LadderNet, encode_model, softmax_delta_readout
from snn.linear_probe import RECIPE, logistic_probe
from snn.local_joint import (
    cosine_eta,
    init_state,
    joint_step,
    sampled_stack,
    train_greedy_cosine,
    train_joint,
)
from snn.local_std import StdConfig, StdLayer, encode_std

OUT = Path("outputs/joint_local")
LAMBDAS = (1e-1, 3e-2, 1e-2, 1e-3, 1e-4)
PROBE = {**RECIPE, "lambdas": list(LAMBDAS)}


def log(msg: str) -> None:
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "progress.log", "a") as handle:
        handle.write(line + "\n")


def readouts(ftr, ty, fva, vy, fte, tey, widths, shared_depths, probe_depths, dev, seed,
             base, results, path):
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
            row["logreg"] = logistic_probe(ftr[:, :col], ty, evals, device=dev, lambdas=LAMBDAS)
        results["rows"].append(row)
        path.write_text(json.dumps(results, indent=1))
        brief = {"depth": d}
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
    return dev, path, cifar.load_split(Path("data/cifar-10"))


def depth_list(text: str, depth: int) -> set[int]:
    return {int(v) for v in text.split(",") if v and int(v) <= depth}


def score(layers, cfg, data, args, dev, path, results, base):
    (tr, ty), (va, vy), (te, tey) = data["train"], data["val"], data["test"]
    t1 = time.time()
    ftr = encode_std(tr, layers, cfg, mode=cfg.mode)
    fva = encode_std(va, layers, cfg, mode=cfg.mode)
    fte = encode_std(te, layers, cfg, mode=cfg.mode) if args.test else None
    results["encode_seconds"] = time.time() - t1
    widths = [v.w.shape[0] * min(4, 32 // 2 ** (i + 1)) ** 2 for i, v in enumerate(layers)]
    readouts(ftr, ty, fva, vy, fte, tey, widths, depth_list(args.shared_depths, len(layers)),
             depth_list(args.probe_depths, len(layers)), dev, args.seed, base, results, path)
    results["done"] = True
    path.write_text(json.dumps(results, indent=1))
    log(f"{args.tag} done")


def cmd_train(args):
    got = setup(args)
    if got is None:
        return
    dev, path, data = got
    tr, ty = data["train"]
    cfg = StdConfig(mode=args.mode, eta=args.eta, epochs=args.epochs, device=dev)
    wpath = OUT / "weights" / f"{args.tag}.pt"
    fpath = OUT / "weights" / f"{args.tag}_final.pt"
    t0 = time.time()
    if fpath.exists():
        saved = torch.load(fpath, weights_only=False)
        layers = [StdLayer(d["w"], d["mean"], d["var"]) for d in saved["layers"]]
        infos, train_s = saved["infos"], saved["train_seconds"]
        log(f"{args.tag} loaded final layers")
    else:
        resume = torch.load(wpath, weights_only=False)["ckpt"] if wpath.exists() else None
        log(f"{args.tag} start {vars(args)}" + (" (resume)" if resume else ""))

        def on_epoch(ck):
            torch.save({"ckpt": ck, "config": asdict(cfg), "args": vars(args)},
                       wpath.with_suffix(".tmp"))
            wpath.with_suffix(".tmp").replace(wpath)
            if "layer" not in ck:
                where = ""
            elif ck.get("state") is not None:
                where = f"layer {ck['layer'] + 1} "
            else:
                where = f"layer {ck['layer']} complete, "
            log(f"{args.tag} {where}epoch {ck['epoch']} saved ({ck['epoch_seconds']:.0f}s)")

        trainer = train_joint if args.cmd == "joint" else train_greedy_cosine
        layers, infos, train_s = trainer(tr, ty, cfg, arm=args.arm, depth=args.depth,
                                         seed=args.seed, resume=resume, on_epoch=on_epoch)
        torch.save({"layers": [v.state() for v in layers], "infos": infos,
                    "train_seconds": train_s, "config": asdict(cfg)}, fpath)
        for i in infos:
            log(f"{args.tag} layer info {json.dumps(i)}")
    results = {"config": asdict(cfg), "args": vars(args), "readout_shared": READOUT,
               "probe": PROBE, "layer_info": infos, "train_seconds_this_launch": train_s,
               "rows": []}
    base = {"tag": args.tag, "regime": args.cmd, "arm": args.arm, "seed": args.seed,
            "mode": args.mode, "eta": args.eta, "epochs": args.epochs}
    score(layers, cfg, data, args, dev, path, results, base)
    log(f"{args.tag} wall {time.time() - t0:.0f}s")


def cmd_std(args):
    """Re-probe saved step-2A layers (supplementary, extended lambda grid)."""
    got = setup(args)
    if got is None:
        return
    dev, path, data = got
    saved = torch.load(args.weights, weights_only=False)
    cfg = StdConfig(**{**saved["config"], "device": dev})
    layers = [StdLayer(d["w"], d["mean"], d["var"]) for d in saved["layers"]]
    results = {"config": asdict(cfg), "args": vars(args), "readout_shared": READOUT,
               "probe": PROBE, "rows": []}
    base = {"tag": args.tag, "regime": "step2a_greedy5", "arm": "kp", "seed": args.seed,
            "mode": cfg.mode}
    args.test = True
    score(layers, cfg, data, args, dev, path, results, base)


def cmd_r2(args):
    got = setup(args)
    if got is None:
        return
    dev, path, data = got
    (tr, ty), (va, vy), (te, tey) = data["train"], data["val"], data["test"]
    model = LadderNet(args.depth, "cnn")
    model.load_state_dict(torch.load(args.ckpt, weights_only=False)["model"])
    ftr = encode_model(model, tr, mode="analog", device=dev)[0]
    fva = encode_model(model, va, mode="analog", device=dev)[0]
    fte = encode_model(model, te, mode="analog", device=dev)[0]
    widths = [256 * min(4, 32 // 2 ** (i + 1)) ** 2 for i in range(args.depth)]
    results = {"args": vars(args), "probe": PROBE, "rows": []}
    base = {"tag": args.tag, "arm": "R2long_cnn", "seed": args.seed, "mode": "analog"}
    readouts(ftr, ty, fva, vy, fte, tey, widths, set(), {args.depth}, dev, args.seed, base,
             results, path)
    results["done"] = True
    path.write_text(json.dumps(results, indent=1))
    log(f"{args.tag} done")


def cmd_smoke(args):
    """Timing smoke: ``--batches`` joint IF steps on D4 (no readout)."""
    torch.set_num_threads(3)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    data = cifar.load_split(Path("data/cifar-10"))
    tr, ty = data["train"]
    cfg = StdConfig(mode="if", eta=0.03, epochs=1, device=dev)
    t = time.time()
    init = sampled_stack(tr, cfg, 4, 0)
    t_init = time.time() - t
    states = [init_state(v.w, 32 // 2 ** (i + 1), cfg, i) for i, v in enumerate(init)]
    from snn.cifar import onoff
    ids = torch.randperm(len(tr))[: args.batches * cfg.batch].split(cfg.batch)
    for k, b in enumerate(ids):
        if k == 2:
            if dev == "mps":
                torch.mps.synchronize()
            t = time.time()
        joint_step(states, onoff(tr[b].to(dev)), ty[b].to(dev), cfg, arm="kp",
                   eta_t=cosine_eta(0.03, k, len(ids)))
    if dev == "mps":
        torch.mps.synchronize()
    per = (time.time() - t) / (len(ids) - 2)
    epoch = per * 352
    log(f"smoke device={dev} sampled-stack init {t_init:.0f}s; joint D4 IF step {per:.3f}s "
        f"-> {epoch:.0f}s/epoch, 20 epochs {20 * epoch / 60:.0f} min")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["joint", "greedy", "std", "r2", "smoke"])
    p.add_argument("--arm", default="kp", choices=["kp", "dfa"])
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", default="if")
    p.add_argument("--eta", type=float, default=0.03)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--test", action="store_true")
    p.add_argument("--shared-depths", default="1,2,3,4")
    p.add_argument("--probe-depths", default="2,4")
    p.add_argument("--weights", default="")
    p.add_argument("--ckpt", default="")
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--tag", default="smoke")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"joint": cmd_train, "greedy": cmd_train, "std": cmd_std, "r2": cmd_r2,
     "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    main()
