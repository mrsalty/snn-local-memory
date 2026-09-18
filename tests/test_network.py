"""Mechanical tests for M1 sparse topology and delayed recurrence."""

import math
from dataclasses import replace

import pytest
import torch

from snn import LIFParameters, Network, Synapses, random_synapses


def _two_cell_network(*, dt_ms: float = 1.0, delay_ms: float = 1.0) -> Network:
    """E cell 0 projects to E cell 1; only cell 0 is externally driven."""
    synapses = Synapses(
        n_exc=2,
        n_inh=0,
        source=torch.tensor([0]),
        target=torch.tensor([1]),
        weight_mv=torch.tensor([2.0], dtype=torch.float64),
    )
    return Network(
        synapses,
        LIFParameters(
            dt_ms=dt_ms,
            tau_m_ms=dt_ms,
            rest_mv=0,
            reset_mv=0,
            threshold_mv=1,
            refractory_ms=0,
        ),
        tau_syn_ms=1000,
        delay_ms=delay_ms,
    )


def test_reference_topology_is_seeded_sparse_and_has_declared_fixed_fan_in():
    graph = random_synapses(seed=7)
    assert graph.n_neurons == 400
    assert graph.source.numel() == 20_000
    for target in range(graph.n_neurons):
        sources = graph.source[graph.target == target]
        assert (sources < graph.n_exc).sum().item() == 40
        assert (sources >= graph.n_exc).sum().item() == 10
    assert not torch.any(graph.source == graph.target)
    keys = graph.target * graph.n_neurons + graph.source
    assert torch.all(keys[1:] > keys[:-1])
    assert torch.all(graph.weight_mv[graph.source < graph.n_exc] > 0)
    assert torch.all(graph.weight_mv[graph.source >= graph.n_exc] < 0)
    assert torch.all(
        graph.weight_mv[(graph.source < graph.n_exc) & (graph.target < graph.n_exc)] == 0.5
    )
    assert torch.all(
        graph.weight_mv[(graph.source < graph.n_exc) & (graph.target >= graph.n_exc)] == 2.0
    )
    assert torch.all(graph.weight_mv[graph.source >= graph.n_exc] == -4.0)


def test_topology_is_reproducible_locally_seeded_and_does_not_change_global_rng():
    rng_before = torch.random.get_rng_state().clone()
    first = random_synapses(seed=11, n_exc=5, n_inh=3, fan_in_exc=2, fan_in_inh=1)
    rng_after = torch.random.get_rng_state()
    same = random_synapses(seed=11, n_exc=5, n_inh=3, fan_in_exc=2, fan_in_inh=1)
    other = random_synapses(seed=12, n_exc=5, n_inh=3, fan_in_exc=2, fan_in_inh=1)
    assert torch.equal(rng_before, rng_after)
    assert torch.equal(first.source, same.source)
    assert torch.equal(first.target, same.target)
    assert torch.equal(first.weight_mv, same.weight_mv)
    assert not torch.equal(first.source, other.source)


def test_default_initial_fast_state_is_zero_and_can_be_recreated_without_touching_weights():
    network = Network(random_synapses(seed=9, n_exc=4, n_inh=2, fan_in_exc=1, fan_in_inh=1))
    first = network.initial_state()
    weights = network.synapses.weight_mv.clone()
    assert torch.all(first.neurons.voltage_mv == network.neurons.rest_mv)
    assert torch.all(first.neurons.refractory_steps_left == 0)
    assert torch.all(first.recurrent_drive_mv == 0)
    assert first.spike_history.shape == (2, 6)
    assert not first.spike_history.any()
    state, _ = network.step(first, torch.zeros(6, dtype=torch.float64))
    reset = network.initial_state()
    assert state is not reset
    assert torch.equal(weights, network.synapses.weight_mv)
    assert torch.equal(reset.recurrent_drive_mv, torch.zeros_like(reset.recurrent_drive_mv))


def test_one_ms_delay_prevents_same_step_cascade_and_has_documented_event_timing():
    network = _two_cell_network()
    state = network.initial_state()
    drive = torch.tensor([2.0, 0.0], dtype=torch.float64)
    state, spikes_at_1 = network.step(state, drive)
    state, spikes_at_2 = network.step(state, torch.zeros_like(drive))
    state, spikes_at_3 = network.step(state, torch.zeros_like(drive))
    assert spikes_at_1.tolist() == [True, False]
    assert not spikes_at_2.any()
    assert spikes_at_3.tolist() == [False, True]
    assert state.recurrent_drive_mv[1].item() == pytest.approx(2.0)


def test_physical_delay_is_preserved_when_timestep_is_refined():
    network = _two_cell_network(dt_ms=0.5, delay_ms=1.0)
    state = network.initial_state()
    drive = torch.tensor([2.0, 0.0], dtype=torch.float64)
    emitted_at = []
    for tick in range(4):
        state, spikes = network.step(state, drive if tick == 0 else torch.zeros_like(drive))
        if spikes.any():
            emitted_at.append(((tick + 1) * 0.5, spikes.tolist()))
    assert emitted_at == [(0.5, [True, False]), (2.0, [False, True])]


def test_synaptic_drive_decays_then_sums_all_arriving_edges_by_target():
    synapses = Synapses(
        n_exc=3,
        n_inh=0,
        source=torch.tensor([0, 1]),
        target=torch.tensor([2, 2]),
        weight_mv=torch.tensor([2.0, 3.0], dtype=torch.float64),
    )
    network = Network(synapses, tau_syn_ms=5)
    original = network.initial_state()
    state = replace(
        original,
        recurrent_drive_mv=torch.tensor([1.0, 2.0, 10.0], dtype=torch.float64),
        spike_history=torch.tensor([[True, True, False], [False, False, False]]),
    )
    next_state, spikes = network.step(state, torch.zeros(3, dtype=torch.float64))
    factor = math.exp(-1 / 5)
    expected = torch.tensor([factor, 2 * factor, 10 * factor + 5], dtype=torch.float64)
    torch.testing.assert_close(next_state.recurrent_drive_mv, expected, rtol=0, atol=1e-12)
    assert not spikes.any()
    assert torch.equal(state.recurrent_drive_mv, torch.tensor([1.0, 2.0, 10.0]))
    assert torch.equal(network.synapses.weight_mv, torch.tensor([2.0, 3.0]))


def test_inhibitory_source_contributes_negative_drive_and_can_block_threshold_crossing():
    synapses = Synapses(
        n_exc=1,
        n_inh=1,
        source=torch.tensor([1]),
        target=torch.tensor([0]),
        weight_mv=torch.tensor([-2.0], dtype=torch.float64),
    )
    parameters = LIFParameters(tau_m_ms=1, rest_mv=0, reset_mv=0, threshold_mv=1, refractory_ms=0)
    network = Network(synapses, parameters, tau_syn_ms=1000)
    state = replace(
        network.initial_state(),
        spike_history=torch.tensor([[False, True], [False, False]]),
    )
    state, spikes = network.step(state, torch.tensor([2.0, 0.0], dtype=torch.float64))
    assert state.recurrent_drive_mv.tolist() == [pytest.approx(-2.0), 0.0]
    assert not spikes.any()


@pytest.mark.parametrize(
    ("source", "target", "weights"),
    [
        ([0], [0], [1.0]),  # self edge
        ([1, 0], [0, 1], [1.0, 1.0]),  # unsorted targets
        ([0, 0], [1, 1], [1.0, 1.0]),  # duplicate
        ([0], [1], [-1.0]),  # inhibitory sign on E source
        ([1], [0], [1.0]),  # excitatory sign on I source
    ],
)
def test_invalid_edge_lists_are_rejected(source, target, weights):
    with pytest.raises(ValueError):
        Synapses(
            n_exc=1,
            n_inh=1,
            source=torch.tensor(source),
            target=torch.tensor(target),
            weight_mv=torch.tensor(weights, dtype=torch.float64),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_exc": 0, "n_inh": 0},
        {"n_exc": 2, "n_inh": 1, "fan_in_exc": 2},
        {"n_exc": 2, "n_inh": 1, "fan_in_inh": 1},
        {"n_exc": 2, "n_inh": 1, "ee_weight_mv": -1},
        {"n_exc": 2, "n_inh": 1, "inhibitory_weight_mv": 1},
    ],
)
def test_invalid_topology_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        random_synapses(seed=1, **kwargs)


def test_invalid_seed_is_rejected():
    with pytest.raises(ValueError, match="seed"):
        random_synapses(seed=-1, n_exc=2, n_inh=1, fan_in_exc=1, fan_in_inh=0)


def test_network_rejects_non_grid_or_zero_delay_and_invalid_fast_state():
    synapses = random_synapses(seed=1, n_exc=2, n_inh=0, fan_in_exc=1, fan_in_inh=0)
    with pytest.raises(ValueError, match="delay_ms"):
        Network(synapses, delay_ms=0)
    with pytest.raises(ValueError, match="integer multiple"):
        Network(synapses, delay_ms=1.5)
    network = Network(synapses)
    state = network.initial_state()
    malformed = replace(state, spike_history=torch.zeros((1, 2), dtype=torch.bool))
    with pytest.raises(ValueError, match="spike_history"):
        network.step(malformed, torch.zeros(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="matching weight dtype"):
        network.step(state, torch.zeros(2, dtype=torch.float32))


def test_network_uses_no_autograd_or_global_rng_and_never_mutates_input_fast_state():
    network = _two_cell_network()
    state = network.initial_state()
    drive = torch.tensor([2.0, 0.0], dtype=torch.float64)
    voltage_before = state.neurons.voltage_mv.clone()
    history_before = state.spike_history.clone()
    rng_before = torch.random.get_rng_state().clone()
    next_state, spikes = network.step(state, drive)
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert torch.equal(state.neurons.voltage_mv, voltage_before)
    assert torch.equal(state.spike_history, history_before)
    assert next_state.neurons.voltage_mv.grad_fn is None
    assert spikes.grad_fn is None
