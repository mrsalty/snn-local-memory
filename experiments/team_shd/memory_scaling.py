"""Training-memory per sample vs sequence length T (bytes). BPTT arms: autograd saved
tensors, with and without the stored input sequence. E-prop: carried traces (T-independent)."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shd_temporal as m  # noqa: E402

B, H = 32, 128
out = {}
for T in (50, 100, 200, 400):
    x = (torch.rand(B, T, m.N_IN) < 0.11).float()
    gen = torch.Generator().manual_seed(0)
    res = {}
    for arm, model in (("bptt", m.ALIFNet(m.ALIFParams(H), gen)), ("gru", m.GRUNet(48, gen))):
        nb, _ = m.saved_tensor_bytes(lambda: model(x))
        res[arm] = {"saved_bytes_per_sample": nb / B,
                    "excluding_input_sequence": (nb - x.numel() * 4) / B}
    N = m.N_IN + H
    res["eprop"] = {"trace_bytes_per_sample": 4 * (N + 6 * H + m.N_CLS + 2 * H * N)}
    res["eprop_lif_no_adaptation_unfiltered"] = {
        "trace_bytes_per_sample_lower_bound": 4 * (N + 6 * H + m.N_CLS),
        "note": "for LIF with no readout filtering, e_ji = psi_j * ev_i factorises; not run here"}
    out[T] = res
print(json.dumps(out, indent=1))
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
json.dump(out, open(os.path.join(root, "docs/experiments/results/team_shd_memory_scaling.json"), "w"),
          indent=1)
