"""Runner for docs/experiments/team_cifar_step2d_protocol.md (step 2D, resumable).

  PYTHONPATH=src python scripts/run_step2d.py greedy --objective predsim --seed 0 \
      [--test] --tag NAME
  PYTHONPATH=src python scripts/run_step2d.py joint --objective pred --tau 0.999 --seed 0 \
      [--test] --tag NAME
  PYTHONPATH=src python scripts/run_step2d.py smoke --batches 20

Every run writes outputs/step2d/results/<tag>.json (``"done": true`` -> skipped when
re-launched); training state is checkpointed every epoch to outputs/step2d/weights/<tag>.pt
and resumed; final calibrated layers go to outputs/step2d/weights/<tag>_final.pt (if that
file exists the run only scores it).  KP arm, IF (T=4), eta 0.03 cosine, 20 epochs, D4.
Readouts are the step-2B ones (``run_joint_local.score``: logistic probe with the lambda
grid {1e-1, 3e-2, 1e-2, 1e-3, 1e-4}; shared softmax-delta readout).
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_joint_local as rjl  # noqa: E402

from snn import cifar  # noqa: E402
from snn.cifar_ladder import READOUT  # noqa: E402
from snn.local_joint import cosine_eta, epoch_batches  # noqa: E402
from snn.local_std import StdConfig, StdLayer, layer_input  # noqa: E402
from snn.local_step2d import (  # noqa: E402
    init_state_obj,
    joint_ema_step,
    layer_step_obj,
    train_greedy_obj,
    train_joint_ema,
)

OUT = Path("outputs/step2d")
rjl.OUT = OUT
log = rjl.log


def cmd_train(args):
    got = rjl.setup(args)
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
        log(f"{args.tag} loaded final layers ({fpath.name})")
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

        if args.cmd == "joint":
            tau = None if args.tau <= 0 else args.tau
            layers, infos, train_s = train_joint_ema(
                tr, ty, cfg, objective=args.objective, depth=args.depth, seed=args.seed,
                tau=tau, resume=resume, on_epoch=on_epoch)
        else:
            layers, infos, train_s = train_greedy_obj(
                tr, ty, cfg, objective=args.objective, depth=args.depth, seed=args.seed,
                resume=resume, on_epoch=on_epoch)
        torch.save({"layers": [v.state() for v in layers], "infos": infos,
                    "train_seconds": train_s, "config": asdict(cfg), "args": vars(args)},
                   fpath)
        for i in infos:
            log(f"{args.tag} layer info {json.dumps(i)}")
    results = {"config": asdict(cfg), "args": vars(args), "readout_shared": READOUT,
               "probe": rjl.PROBE, "layer_info": infos, "train_seconds_this_launch": train_s,
               "rows": []}
    base = {"tag": args.tag, "regime": args.cmd, "arm": "kp", "objective": args.objective,
            "tau": args.tau if args.cmd == "joint" else None, "seed": args.seed,
            "mode": args.mode, "eta": args.eta, "epochs": args.epochs}
    rjl.score(layers, cfg, data, args, dev, path, results, base)
    log(f"{args.tag} wall {time.time() - t0:.0f}s")


def cmd_smoke(args):
    """Timing smoke (no results): ``--batches`` steps of each new trainer step on D4."""
    torch.set_num_threads(3)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    data = cifar.load_split(Path("data/cifar-10"))
    tr, ty = data["train"]
    cfg = StdConfig(mode="if", eta=0.03, epochs=20, device=dev)
    from snn.cifar import onoff
    from snn.local_joint import sampled_stack

    init_w = [v.w for v in sampled_stack(tr, cfg, 4, 0)]
    for tau in (None, 0.999):
        states = [init_state_obj(w, 32 // 2 ** (i + 1), cfg, i, "pred")
                  for i, w in enumerate(init_w)]
        emas = [None] * 3
        ids_all = epoch_batches(len(tr), cfg.batch, 0, 0)
        t0 = time.time()
        for k, ids in enumerate(ids_all[: args.batches]):
            joint_ema_step(states, emas, onoff(tr[ids].to(dev)), ty[ids].to(dev), cfg,
                           objective="pred", tau=tau, eta_t=cosine_eta(0.03, k, 7040))
        torch.mps.synchronize() if dev == "mps" else None
        dt = (time.time() - t0) / args.batches
        log(f"smoke joint tau={tau}: {dt:.3f}s/step -> {dt * 352:.0f}s/epoch")
    for obj in ("pred", "frozenhead", "predsim"):
        st = init_state_obj(init_w[0], 16, cfg, 0, obj)
        t0 = time.time()
        for ids in epoch_batches(len(tr), cfg.batch, 0, 0)[: args.batches]:
            x = layer_input(tr[ids], [], cfg)
            layer_step_obj(st, x, ty[ids].to(dev), cfg, objective=obj, eta_t=0.03)
        torch.mps.synchronize() if dev == "mps" else None
        dt = (time.time() - t0) / args.batches
        log(f"smoke greedy L1 {obj}: {dt:.3f}s/step -> {dt * 352:.0f}s/epoch")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["greedy", "joint", "smoke"])
    p.add_argument("--objective", default="pred", choices=["pred", "frozenhead", "predsim"])
    p.add_argument("--tau", type=float, default=0.0, help="joint only; <= 0 -> no EMA copy")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", default="if")
    p.add_argument("--eta", type=float, default=0.03)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--test", action="store_true")
    p.add_argument("--shared-depths", default="1,2,3,4")
    p.add_argument("--probe-depths", default="2,4")
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--tag", default="smoke")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (cmd_smoke if a.cmd == "smoke" else cmd_train)(a)


if __name__ == "__main__":
    main()
