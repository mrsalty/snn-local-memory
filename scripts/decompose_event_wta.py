"""Experiment 033 diagnostic: features x inference-code decomposition (validation only).

Crosses two weight banks (event-WTA learned with the frozen 033 config; exp-025
top-k learned; plus their shared sampled initialisation) with two inference
codes (event-WTA spike rates; exp-025 top-16 graded spike-trace evidence).
Every cell uses a fresh readout on the training split and scores the fixed
validation split. Seed 0. No test data are loaded.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from snn.event_wta import encode, init_state, learn, learn_nlms_readout
from snn.local_classifier import learn_readout, learn_spike_features, spike_features

sys.path.insert(0, str(Path(__file__).parent))
from run_event_wta_classifier import make_config, mean_cosine, split  # noqa: E402


def topk_code(x, weights, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.cat(
        [spike_features(b, weights, winners=16, steps=8, generator=g) for b in x.split(256)]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, y, validation, vy = split(args.data)
    config = make_config(json.loads(args.freeze.read_text())["frozen"], train, seed=0)
    wta_state, _ = learn(train, config, seed=0)
    initial = init_state(train, config, seed=0)
    banks = {
        "init": initial.weights,
        "event_wta_learned": wta_state.weights,
        "exp025_topk_learned": learn_spike_features(train, width=1024, steps=8, seed=0),
    }
    rows = []
    for name, weights in banks.items():
        # event-WTA code with this bank (thresholds of the learned WTA state only for its own bank)
        state = init_state(train, config, seed=0)
        state.weights = weights.clone()
        state.ff = weights.mean(0)
        if name == "event_wta_learned":
            state.ff, state.theta = wta_state.ff, wta_state.theta
        h_tr, _ = encode(train, state, config, seed=10)
        h_va, _ = encode(validation, state, config, seed=20)
        event_acc = float(((h_va @ learn_nlms_readout(h_tr, y)).argmax(1) == vy).double().mean())
        t_tr, t_va = topk_code(train, weights, 10), topk_code(validation, weights, 20)
        topk_acc = float(((t_va @ learn_readout(t_tr, y)).argmax(1) == vy).double().mean())
        topk_nlms = float(((t_va @ learn_nlms_readout(t_tr, y)).argmax(1) == vy).double().mean())
        rows.append(
            {
                "bank": name,
                "weight_cosine_mean": mean_cosine(weights),
                "event_wta_code_nlms": event_acc,
                "topk16_code_delta_readout": topk_acc,
                "topk16_code_nlms": topk_nlms,
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"data": str(args.data), "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
