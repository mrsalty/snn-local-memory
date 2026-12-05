"""Runner for docs/experiments/team_cifar_joint_fix_protocol.md (step 2C, resumable).

  PYTHONPATH=src python scripts/run_joint_fix.py reprobe --weights PATH --arm kp_std \
      --seed 0 --tag NAME
  PYTHONPATH=src python scripts/run_joint_fix.py joint --arm kp --variant stagger \
      [--head2] --seed 0 --eta 0.03 --epochs 20 [--test] --tag NAME
  PYTHONPATH=src python scripts/run_joint_fix.py greedy2 --arm kp --seed 0 --eta 0.03 \
      --epochs 20 [--test] --tag NAME

Every run writes outputs/joint_fix/results/<tag>.json (``"done": true`` -> skipped when
re-launched); training state is checkpointed every epoch to outputs/joint_fix/weights/
<tag>.pt and resumed; final calibrated layers go to outputs/joint_fix/weights/<tag>_final.pt
(if that file exists the run only scores it).  Mode is IF (T=4) throughout.  The readouts
are the step-2B ones (``run_joint_local.readouts``: logistic probe with the lambda grid
{1e-1, 3e-2, 1e-2, 1e-3, 1e-4}, and the shared softmax-delta readout).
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

from snn.cifar_ladder import READOUT  # noqa: E402
from snn.local_joint_fix import train_greedy_head2, train_joint_fix  # noqa: E402
from snn.local_std import StdConfig, StdLayer  # noqa: E402

OUT = Path("outputs/joint_fix")
rjl.OUT = OUT  # rjl.log / rjl.setup write here
log = rjl.log


def cmd_reprobe(args):
    """Re-probe saved step-2A layers with the wide lambda grid (no training)."""
    got = rjl.setup(args)
    if got is None:
        return
    dev, path, data = got
    saved = torch.load(args.weights, weights_only=False)
    cfg = StdConfig(**{**saved["config"], "device": dev})
    layers = [StdLayer(d["w"], d["mean"], d["var"]) for d in saved["layers"]]
    log(f"{args.tag} start {vars(args)}")
    results = {"config": asdict(cfg), "args": vars(args), "probe": rjl.PROBE, "rows": []}
    base = {"tag": args.tag, "regime": "step2a_greedy5", "arm": args.arm, "seed": args.seed,
            "mode": cfg.mode}
    args.test = True
    rjl.score(layers, cfg, data, args, dev, path, results, base)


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
            layers, infos, train_s = train_joint_fix(
                tr, ty, cfg, arm=args.arm, depth=args.depth, seed=args.seed,
                variant=args.variant, head2=args.head2, resume=resume, on_epoch=on_epoch)
        else:
            layers, infos, train_s = train_greedy_head2(
                tr, ty, cfg, arm=args.arm, depth=args.depth, seed=args.seed, resume=resume,
                on_epoch=on_epoch)
        torch.save({"layers": [v.state() for v in layers], "infos": infos,
                    "train_seconds": train_s, "config": asdict(cfg), "args": vars(args)},
                   fpath)
        for i in infos:
            log(f"{args.tag} layer info {json.dumps(i)}")
    results = {"config": asdict(cfg), "args": vars(args), "readout_shared": READOUT,
               "probe": rjl.PROBE, "layer_info": infos, "train_seconds_this_launch": train_s,
               "rows": []}
    base = {"tag": args.tag, "regime": args.cmd, "arm": args.arm, "variant": args.variant,
            "head2": args.head2 or args.cmd == "greedy2", "seed": args.seed, "mode": args.mode,
            "eta": args.eta, "epochs": args.epochs}
    rjl.score(layers, cfg, data, args, dev, path, results, base)
    log(f"{args.tag} wall {time.time() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["reprobe", "joint", "greedy2"])
    p.add_argument("--arm", default="kp")
    p.add_argument("--variant", default="none")
    p.add_argument("--head2", action="store_true")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", default="if")
    p.add_argument("--eta", type=float, default=0.03)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--test", action="store_true")
    p.add_argument("--shared-depths", default="1,2,3,4")
    p.add_argument("--probe-depths", default="2,4")
    p.add_argument("--weights", default="")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"reprobe": cmd_reprobe, "joint": cmd_train, "greedy2": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
