"""Experiment 033: event-WTA v2 encoder (no top-k) with an NLMS label readout.

Stages (see docs/experiments/team_event_wta_v2.md):

  stage0   Attribution ablation: the frozen 026 encoder with an NLMS readout.
  screen   Stage 1 label-free diagnostic gate + Stage 2 validation accuracy
           for gate-passing cells only; writes the frozen best config.
  confirm  --freeze SCREEN.json: seeds 0-2 on the official test split, with
           no-learning, shuffled-label and (optionally) exp-025 top-k controls.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from snn.event_wta import (
    WTAConfig,
    calibrate_theta0,
    encode,
    init_state,
    learn,
    learn_nlms_readout,
    usage_diagnostics,
)
from snn.mnist import load

GATE = {"active_min": 4.0, "active_max": 32.0, "usage_min": 0.90, "gini_max": 0.60}


def split(data: Path):
    images, labels = load(data, train=True)
    x = images.flatten(1).to(torch.float32) / 255
    validation_ids = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[validation_ids] = False
    return x[mask], labels[mask], x[validation_ids], labels[validation_ids]


def score(h, readout, labels):
    return float(((h @ readout).argmax(1) == labels).double().mean())


def mean_cosine(weights):
    n = len(weights)
    return float(((weights @ weights.T).sum() - n) / (n * (n - 1)))


def passes(diag):
    return (
        GATE["active_min"] <= diag["active_per_example_mean"] <= GATE["active_max"]
        and diag["feature_usage_fraction"] >= GATE["usage_min"]
        and diag["usage_gini"] < GATE["gini_max"]
    )


def make_config(base: dict, train, seed=0) -> WTAConfig:
    """Relative grid values -> absolute config; theta0 is label-free calibrated."""
    config = WTAConfig(
        **{
            k: v
            for k, v in base.items()
            if k in WTAConfig.__dataclass_fields__
            and k not in ("theta0", "g_lat", "v_floor", "theta_plus")
        }
    )
    theta0 = calibrate_theta0(train, config, seed=seed) * base.get("theta0_scale", 1.0)
    return replace(
        config,
        theta0=theta0,
        g_lat=base["g_lat_rel"] * theta0,
        v_floor=base.get("v_floor_rel", 1.0) * theta0,
        theta_plus=base["theta_plus_rel"] * theta0,
    )


def stage0(args, train, y, validation, vy):
    from snn.spike_competitive import event_features, learn_event_features

    config = {"width": 512, "steps": 8, "threshold": 4.0, "inhibition": 1.0}
    rows = {}
    for name, epochs in (("trained_026_encoder", 3), ("untrained_026_encoder", 0)):
        weights = learn_event_features(train, seed=0, epochs=epochs, **config)
        enc = {k: config[k] for k in ("steps", "threshold", "inhibition")}

        def run(x, seed, weights=weights, enc=enc):
            g = torch.Generator().manual_seed(seed)
            return torch.cat(
                [event_features(b, weights, generator=g, **enc)[0] for b in x.split(512)]
            )

        h_train, h_val = run(train, 10), run(validation, 20)
        readout = learn_nlms_readout(h_train, y)
        rows[name] = {
            "nlms_validation_accuracy": score(h_val, readout, vy),
            "readout_finite": bool(torch.isfinite(readout).all()),
            "mean_rate": float(h_val.mean()),
            "pairwise_weight_cosine_mean": float(
                ((weights @ weights.T).sum() - len(weights)) / (len(weights) * (len(weights) - 1))
            ),
            **usage_diagnostics(h_val),
        }
        print(name, json.dumps(rows[name]), flush=True)
    return {"stage": 0, "config_026": config, "results": rows}


def screen(args, train, y, validation, vy):
    rows = []
    for g_ff in args.g_ff:
        for g_lat_rel in args.g_lat:
            for theta_plus_rel in args.theta_plus:
                base = {
                    "width": args.width,
                    "steps": args.steps,
                    "micro": args.micro,
                    "g_ff": g_ff,
                    "g_lat_rel": g_lat_rel,
                    "theta_plus_rel": theta_plus_rel,
                    "theta0_scale": args.theta0_scale,
                    "v_floor_rel": args.v_floor_rel,
                    "epochs": args.epochs,
                    "tau_theta": args.tau_theta,
                    "readout_code": args.readout_code,
                    "learn_gate": args.learn_gate,
                }
                config = make_config(base, train)
                start = time.time()
                state, train_diag = learn(train, config, seed=0)
                h_val, val_events = encode(validation, state, config, seed=20)
                diag = usage_diagnostics(h_val)
                row = {
                    **base,
                    "theta0": config.theta0,
                    "train_diagnostics": train_diag,
                    "validation_diagnostics": diag,
                    "validation_events": val_events.as_dict(),
                    "diagnostic_gate": passes(diag),
                }
                # Stage 2: accuracy only for gate-passing cells.
                if row["diagnostic_gate"]:
                    h_train, _ = encode(train, state, config, seed=10)
                    readout = learn_nlms_readout(h_train, y, seed=0)
                    row["validation_accuracy"] = score(h_val, readout, vy)
                    if args.control:
                        initial = init_state(train, config, seed=0)
                        c_train, _ = encode(train, initial, config, seed=10)
                        c_val, _ = encode(validation, initial, config, seed=20)
                        row["no_learning_validation_accuracy"] = score(
                            c_val, learn_nlms_readout(c_train, y, seed=0), vy
                        )
                        row["init_weight_cosine_mean"] = mean_cosine(initial.weights)
                    row["weight_cosine_mean"] = mean_cosine(state.weights)
                row["seconds"] = time.time() - start
                rows.append(row)
                brief = {
                    k: row.get(k)
                    for k in (
                        "g_ff",
                        "g_lat_rel",
                        "theta_plus_rel",
                        "theta0",
                        "learn_gate",
                        "diagnostic_gate",
                        "validation_accuracy",
                        "no_learning_validation_accuracy",
                        "weight_cosine_mean",
                        "init_weight_cosine_mean",
                    )
                }
                brief.update(
                    {
                        k: diag[k]
                        for k in (
                            "active_per_example_mean",
                            "feature_usage_fraction",
                            "usage_gini",
                            "silent_fraction",
                        )
                    }
                )
                print(json.dumps(brief), flush=True)
    passing = [r for r in rows if r["diagnostic_gate"]]
    frozen = None
    if passing:
        best = max(passing, key=lambda r: r["validation_accuracy"])
        frozen = {
            k: best[k]
            for k in (
                "width",
                "steps",
                "micro",
                "g_ff",
                "g_lat_rel",
                "theta_plus_rel",
                "theta0_scale",
                "v_floor_rel",
                "epochs",
                "tau_theta",
                "readout_code",
                "learn_gate",
            )
        }
        frozen["validation_accuracy"] = best["validation_accuracy"]
    return {
        "stage": "screen",
        "gate": GATE,
        "train_count": len(train),
        "validation_count": len(validation),
        "screen": rows,
        "frozen": frozen,
    }


def topk_025(train, y, test, seed):
    from snn.local_classifier import learn_readout, learn_spike_features, spike_features

    weights = learn_spike_features(train, width=1024, steps=8, seed=seed)

    def run(x, s):
        g = torch.Generator().manual_seed(s)
        return torch.cat(
            [spike_features(b, weights, winners=16, steps=8, generator=g) for b in x.split(256)]
        )

    readout = learn_readout(run(train, 10 + seed), y, seed=seed)
    return run(test, 20 + seed), readout


def confirm(args, train, y, validation, vy):
    base = json.loads(args.freeze.read_text())["frozen"]
    test_images, test_labels = load(args.data, train=False)
    test = test_images.flatten(1).to(torch.float32) / 255
    results = []
    for seed in args.seeds:
        config = make_config(base, train, seed=seed)
        state, train_diag = learn(train, config, seed=seed)
        h_train, train_events = encode(train, state, config, seed=10 + seed)
        h_test, test_events = encode(test, state, config, seed=20 + seed)
        readout = learn_nlms_readout(h_train, y, seed=seed)
        g = torch.Generator().manual_seed(1000 + seed)
        shuffled = learn_nlms_readout(h_train, y[torch.randperm(len(y), generator=g)], seed=seed)
        initial = init_state(train, config, seed=seed)  # identical init, no learning, theta = 0
        c_train, _ = encode(train, initial, config, seed=10 + seed)
        c_test, control_events = encode(test, initial, config, seed=20 + seed)
        control = learn_nlms_readout(c_train, y, seed=seed)
        row = {
            "seed": seed,
            "theta0": config.theta0,
            "accuracy": score(h_test, readout, test_labels),
            "no_learning_control": score(c_test, control, test_labels),
            "shuffled_label_readout": score(h_test, shuffled, test_labels),
            "readout_finite": bool(torch.isfinite(readout).all()),
            "test_diagnostics": usage_diagnostics(h_test),
            "control_test_diagnostics": usage_diagnostics(c_test),
            "test_events": test_events.as_dict(),
            "control_test_events": control_events.as_dict(),
            "train_encode_events": train_events.as_dict(),
            "train_diagnostics": train_diag,
            "time_steps": config.steps * config.micro,
        }
        if args.topk:
            topk_test, topk_readout = topk_025(train, y, test, seed)
            row["exp025_topk_encoder"] = score(topk_test, topk_readout, test_labels)
        results.append(row)
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in ("seed", "accuracy", "no_learning_control", "shuffled_label_readout")
                }
                | ({"exp025": row["exp025_topk_encoder"]} if args.topk else {})
            ),
            flush=True,
        )
    summary = {}
    for key in ("accuracy", "no_learning_control", "shuffled_label_readout", "exp025_topk_encoder"):
        if key in results[0]:
            values = torch.tensor([r[key] for r in results], dtype=torch.float64)
            summary[key] = {
                "mean": float(values.mean()),
                "std": float(values.std()) if len(values) > 1 else 0.0,
            }
    return {
        "stage": "confirm",
        "data": str(args.data),
        "frozen": base,
        "test_count": len(test),
        "seed_results": results,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("stage0", "screen", "confirm"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--topk", action="store_true", help="also rerun the exp-025 top-k encoder")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--g-ff", type=float, nargs="+", default=[0.8, 1.0])
    parser.add_argument("--g-lat", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--theta-plus", type=float, nargs="+", default=[0.0, 0.05])
    parser.add_argument("--theta0-scale", type=float, default=1.0)
    parser.add_argument("--v-floor-rel", type=float, default=1.0)
    parser.add_argument("--tau-theta", type=float, default=1.0e4)
    parser.add_argument(
        "--control", action="store_true", help="screen: add no-learning val control"
    )
    parser.add_argument("--learn-gate", choices=("spike", "uninhibited"), default="spike")
    parser.add_argument("--readout-code", choices=("rate", "slow_synapse"), default="rate")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, y, validation, vy = split(args.data)
    report = {"stage0": stage0, "screen": screen, "confirm": confirm}[args.stage](
        args, train, y, validation, vy
    )
    report["torch"] = torch.__version__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
