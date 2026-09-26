"""Exploratory, label-informed weights on unchanged experiment wiring; no learning."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch

from snn.encoding import grid_patterns, random_encoding
from snn.experiment import (
    ExperimentConfig,
    _summary,
    evaluate_condition,
    evaluate_empty_cue,
    shuffled_ee_weights,
)
from snn.lif import LIFParameters
from snn.network import Network, random_synapses
from snn.plasticity import initial_plasticity_state


def oracle_weights(network, encoding, patterns, strength):
    """Set existing same-pattern E→E edges to strength, all other E→E to zero."""
    if not math.isfinite(strength) or not 0 <= strength <= 8:
        raise ValueError("strength must be finite and within the original 0–8 mV bounds")
    membership = torch.zeros((encoding.n_features, len(patterns)), dtype=torch.bool)
    for index, pattern in enumerate(patterns):
        membership[pattern, index] = True
    related = (membership[:, None, :] & membership[None, :, :]).any(dim=2)
    feature = torch.empty(encoding.n_exc, dtype=torch.int64)
    for index, cells in enumerate(encoding.populations):
        feature[cells] = index
    state = initial_plasticity_state(network.synapses)
    ee = (network.synapses.source < encoding.n_exc) & (network.synapses.target < encoding.n_exc)
    weights = state.weight_mv.clone()
    weights[ee] = strength * related[
        feature[network.synapses.source[ee]], feature[network.synapses.target[ee]]
    ].to(weights.dtype)
    return replace(state, weight_mv=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.5, 1, 2, 4, 8])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs/oracle-probe"))
    args = parser.parse_args()
    if any(seed < 0 or seed >= 100 for seed in args.seeds):
        parser.error("use development seeds 0–99")
    config = ExperimentConfig(retrieval_trials=args.trials)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        network = Network(random_synapses(seed=10 * seed), neurons=LIFParameters())
        encoding = random_encoding(seed=10 * seed + 1)
        patterns = grid_patterns()
        arms = [("original", initial_plasticity_state(network.synapses), "normal")]
        for strength in args.strengths:
            state = oracle_weights(network, encoding, patterns, strength)
            arms.extend(
                [
                    (f"oracle-{strength:g}", state, "normal"),
                    (
                        f"shuffled-{strength:g}",
                        shuffled_ee_weights(network, state, seed=10 * seed + 6),
                        "normal",
                    ),
                ]
            )
        arms.append(("no-recurrence", arms[0][1], "no_recurrence"))
        results = {}
        for name, state, mode in arms:
            records, _ = evaluate_condition(
                network,
                encoding,
                patterns,
                state,
                root_seed=seed,
                condition=name,
                mode=mode,
                config=config,
            )
            summary = _summary(records)
            summary["max_exc_window_rate_hz"] = max(r.max_exc_window_rate_hz for r in records)
            summary["mean_active_features"] = sum(r.primary.active_features for r in records) / len(
                records
            )
            results[name] = {
                "summary": summary,
                "empty_cue": evaluate_empty_cue(
                    network, encoding, state, root_seed=seed, config=config
                ),
                "records": [r.as_dict() for r in records],
            }
        payload = {
            "seed": seed,
            "config": asdict(config),
            "strengths": args.strengths,
            "method": "existing same-pattern E→E edges strong, other E→E zero; no training",
            "results": results,
        }
        (args.output / f"seed-{seed}.json").write_text(json.dumps(payload, indent=2) + "\n")
        for name, result in results.items():
            s = result["summary"]
            print(
                f"seed={seed} {name}: recovery={s['primary_recovery']:.3f} "
                f"fpr={s['primary_fpr']:.3f} f1={s['primary_f1']:.3f} "
                f"max_hz={s['max_exc_window_rate_hz']:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
