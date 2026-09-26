"""Check the diagnostic changes weights only, using the intended pattern relation."""

import importlib.util
from pathlib import Path

import torch

from snn.encoding import grid_patterns, random_encoding
from snn.network import Network, random_synapses

spec = importlib.util.spec_from_file_location(
    "oracle_probe", Path(__file__).resolve().parents[1] / "scripts/run_oracle_probe.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_oracle_preserves_wiring_and_fixed_weights():
    network = Network(random_synapses(seed=0))
    encoding = random_encoding(seed=1)
    graph = network.synapses
    original = graph.weight_mv.clone()
    state = module.oracle_weights(network, encoding, grid_patterns(), 4.0)
    ee = (graph.source < graph.n_exc) & (graph.target < graph.n_exc)
    assert torch.equal(state.weight_mv[~ee], original[~ee])
    assert torch.equal(graph.weight_mv, original)
    features = torch.empty(graph.n_exc, dtype=torch.int64)
    for index, cells in enumerate(encoding.populations):
        features[cells] = index
    source, target = features[graph.source[ee]], features[graph.target[ee]]
    expected = ((source // 4 == target // 4) | (source % 4 == target % 4)).double() * 4
    assert torch.equal(state.weight_mv[ee], expected)
    assert not state.pre_trace.any()
    assert not state.post_trace.any()
