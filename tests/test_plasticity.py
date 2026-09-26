"""Isolated M2 tests for local traces and edge-local learning updates."""

from dataclasses import replace

import pytest
import torch

from snn import (
    LIFParameters,
    Network,
    PlasticityParameters,
    PlasticityState,
    Synapses,
    initial_plasticity_state,
    reset_traces,
    update,
)


def _mixed_synapses() -> Synapses:
    """Two E cells and one I cell, in required target/source sort order."""
    return Synapses(
        n_exc=2,
        n_inh=1,
        source=torch.tensor([1, 2, 0, 0]),
        target=torch.tensor([0, 0, 1, 2]),
        weight_mv=torch.tensor([0.5, -4.0, 0.5, 2.0], dtype=torch.float64),
    )


def _events(*active: int) -> torch.Tensor:
    events = torch.zeros(3, dtype=torch.bool)
    events[list(active)] = True
    return events


def _state(*, weights=None, pre=None, post=None, pre_rate=None, post_rate=None) -> PlasticityState:
    return PlasticityState(
        torch.tensor([0.5, -4.0, 0.5, 2.0] if weights is None else weights, dtype=torch.float64),
        torch.tensor([0.0, 0.0, 0.0] if pre is None else pre, dtype=torch.float64),
        torch.tensor([0.0, 0.0, 0.0] if post is None else post, dtype=torch.float64),
        torch.tensor([0.0, 0.0, 0.0] if pre_rate is None else pre_rate, dtype=torch.float64),
        torch.tensor([0.0, 0.0, 0.0] if post_rate is None else post_rate, dtype=torch.float64),
    )


def test_initial_state_copies_weights_and_reset_traces_preserves_them():
    synapses = _mixed_synapses()
    state = initial_plasticity_state(synapses)
    assert torch.equal(state.weight_mv, synapses.weight_mv)
    assert state.weight_mv.data_ptr() != synapses.weight_mv.data_ptr()
    assert not state.pre_trace.any() and not state.post_trace.any()
    assert not state.pre_rate.any() and not state.post_rate.any()
    learned = replace(
        state, weight_mv=state.weight_mv + 0.25, pre_trace=torch.ones(3), post_trace=torch.ones(3)
    )
    reset = reset_traces(learned)
    assert torch.equal(reset.weight_mv, learned.weight_mv)
    assert reset.weight_mv.data_ptr() != learned.weight_mv.data_ptr()
    assert not reset.pre_trace.any() and not reset.post_trace.any()
    assert torch.equal(reset.pre_rate, learned.pre_rate)
    assert torch.equal(reset.post_rate, learned.post_rate)


def test_covariance_rule_strengthens_unusually_correlated_activity_and_weakens_mismatch():
    synapses = _mixed_synapses()
    params = PlasticityParameters(
        rule="covariance",
        eta_covariance_mv=0.1,
        tau_pre_ms=1,
        tau_post_ms=1,
        tau_rate_ms=100,
    )
    correlated = update(
        synapses,
        _state(pre=[0, 2, 0], pre_rate=[0, 0.1, 0]),
        _events(),
        _events(0),
        params,
        dt_ms=1,
    )
    mismatch = update(
        synapses,
        _state(pre=[0, 0.01, 0], pre_rate=[0, 0.1, 0]),
        _events(),
        _events(0),
        params,
        dt_ms=1,
    )
    assert correlated.weight_mv[0].item() > _state().weight_mv[0].item()
    assert mismatch.weight_mv[0].item() < _state().weight_mv[0].item()
    assert torch.equal(correlated.weight_mv[1:], _state().weight_mv[1:])


def test_covariance_rate_is_persistent_but_short_traces_reset_between_presentations():
    state = _state(pre=[0, 2, 0], post=[3, 0, 0], pre_rate=[0, 0.2, 0], post_rate=[0.3, 0, 0])
    reset = reset_traces(state)
    assert not reset.pre_trace.any() and not reset.post_trace.any()
    assert torch.equal(reset.pre_rate, state.pre_rate)
    assert torch.equal(reset.post_rate, state.post_rate)


def test_hebbian_rule_potentiates_from_either_prior_pre_or_prior_post_activity():
    synapses = _mixed_synapses()
    params = PlasticityParameters(
        rule="hebbian", eta_hebb_mv=0.1, tau_pre_ms=1e12, tau_post_ms=1e12
    )
    pre_first = update(synapses, _state(pre=[0, 2, 0]), _events(), _events(0), params, dt_ms=1)
    post_first = update(synapses, _state(post=[3, 0, 0]), _events(1), _events(), params, dt_ms=1)
    assert pre_first.weight_mv[0].item() == pytest.approx(0.7)
    assert post_first.weight_mv[0].item() == pytest.approx(0.8)
    # Only the E source → E target edge changed; E→I and I-outgoing are fixed.
    assert torch.equal(pre_first.weight_mv[1:], _state().weight_mv[1:])
    assert torch.equal(post_first.weight_mv[1:], _state().weight_mv[1:])


def test_stdp_potentiates_causal_order_and_depresses_anti_causal_order():
    synapses = _mixed_synapses()
    params = PlasticityParameters(
        rule="stdp", eta_plus_mv=0.1, eta_minus_mv=0.2, tau_pre_ms=1e12, tau_post_ms=1e12
    )
    causal = update(synapses, _state(pre=[0, 2, 0]), _events(), _events(0), params, dt_ms=1)
    anti_causal = update(synapses, _state(post=[3, 0, 0]), _events(1), _events(), params, dt_ms=1)
    assert causal.weight_mv[0].item() == pytest.approx(0.7)
    assert anti_causal.weight_mv[0].item() == pytest.approx(0.0)


def test_selective_inhibition_locally_recruits_and_then_spares_an_assembly():
    synapses = _mixed_synapses()
    params = PlasticityParameters(
        rule="selective_inhibition",
        eta_hebb_mv=0.1,
        eta_ei_mv=0.2,
        eta_ie_release_mv=0.3,
        tau_pre_ms=1e12,
        tau_post_ms=1e12,
    )
    # E1's earlier activity with an E0 and I2 spike strengthens the E1→E0
    # association. I2's earlier activity with E0 releases inhibition on E0,
    # while E0's earlier activity with I2 strengthens E0→I2.
    learned = update(
        synapses,
        _state(pre=[2, 2, 3]),
        _events(),
        _events(0, 2),
        params,
        dt_ms=1,
    )
    assert learned.weight_mv[0].item() == pytest.approx(0.7)  # E1 → E0
    assert learned.weight_mv[1].item() == pytest.approx(-3.1)  # I2 → E0, less inhibition
    assert learned.weight_mv[3].item() == pytest.approx(2.4)  # E0 → I2
    # The unavailable I→E target has no plastic edge in this tiny graph; no
    # labels, patterns, or non-local values were supplied to the update.


def test_selective_inhibition_uses_separate_ei_and_ie_bounds():
    synapses = _mixed_synapses()
    learned = update(
        synapses,
        _state(pre=[10, 0, 10]),
        _events(),
        _events(0, 2),
        PlasticityParameters(
            rule="selective_inhibition",
            eta_ei_mv=1,
            eta_ie_release_mv=1,
            tau_pre_ms=1e12,
            tau_post_ms=1e12,
            weight_max_mv=2.1,
            ei_weight_max_mv=2.1,
            inhibitory_weight_max_mv=-3.5,
        ),
        dt_ms=1,
    )
    assert learned.weight_mv[3].item() == pytest.approx(2.1)
    assert learned.weight_mv[1].item() == pytest.approx(-3.5)


@pytest.mark.parametrize("rule", ["hebbian", "stdp"])
def test_equal_time_pre_and_post_events_do_not_form_a_zero_lag_pair(rule):
    synapses = _mixed_synapses()
    state = _state()
    next_state = update(
        synapses,
        state,
        _events(1),
        _events(0),
        PlasticityParameters(rule=rule),
        dt_ms=1,
    )
    assert torch.equal(next_state.weight_mv, state.weight_mv)
    assert next_state.pre_trace[1].item() == 1
    assert next_state.post_trace[0].item() == 1


def test_traces_decay_before_current_events_and_use_independent_time_constants():
    synapses = _mixed_synapses()
    state = _state(pre=[0, 2, 0], post=[3, 0, 0])
    params = PlasticityParameters(rule="fixed", tau_pre_ms=2, tau_post_ms=4)
    next_state = update(synapses, state, _events(1), _events(0), params, dt_ms=2)
    assert next_state.pre_trace[1].item() == pytest.approx(
        2 / torch.exp(torch.tensor(1.0)).item() + 1
    )
    assert next_state.post_trace[0].item() == pytest.approx(
        3 / torch.exp(torch.tensor(0.5)).item() + 1
    )
    assert torch.equal(next_state.weight_mv, state.weight_mv)


def test_e_to_e_bounds_apply_without_changing_fixed_nonplastic_edges():
    synapses = _mixed_synapses()
    upper = update(
        synapses,
        _state(pre=[0, 10, 0]),
        _events(),
        _events(0),
        PlasticityParameters(rule="hebbian", eta_hebb_mv=1, weight_max_mv=0.6, tau_pre_ms=1e12),
        dt_ms=1,
    )
    lower = update(
        synapses,
        _state(post=[10, 0, 0]),
        _events(1),
        _events(),
        PlasticityParameters(rule="stdp", eta_minus_mv=1, weight_min_mv=0.2, tau_post_ms=1e12),
        dt_ms=1,
    )
    assert upper.weight_mv[0].item() == pytest.approx(0.6)
    assert lower.weight_mv[0].item() == pytest.approx(0.2)
    assert torch.equal(upper.weight_mv[1:], _state().weight_mv[1:])
    assert torch.equal(lower.weight_mv[1:], _state().weight_mv[1:])


def test_fixed_rule_leaves_all_weights_unchanged_even_if_bounds_differ():
    synapses = _mixed_synapses()
    state = _state(weights=[9, -4, 0.5, 2], pre=[0, 5, 0])
    next_state = update(
        synapses,
        state,
        _events(),
        _events(0),
        PlasticityParameters(rule="fixed", weight_max_mv=1),
        dt_ms=1,
    )
    assert torch.equal(next_state.weight_mv, state.weight_mv)


def test_disabled_learning_freezes_weights_and_traces_exactly():
    synapses = _mixed_synapses()
    state = _state(pre=[0, 2, 0], post=[1, 0, 0])
    frozen = update(
        synapses,
        state,
        _events(1),
        _events(0),
        PlasticityParameters(rule="hebbian"),
        dt_ms=1,
        enabled=False,
    )
    assert frozen is state


def test_update_is_pure_and_does_not_consume_global_randomness_or_build_a_graph():
    synapses = _mixed_synapses()
    state = _state(pre=[0, 2, 0])
    weights_before = state.weight_mv.clone()
    pre_before = state.pre_trace.clone()
    post_before = state.post_trace.clone()
    rng_before = torch.random.get_rng_state().clone()
    next_state = update(
        synapses,
        state,
        _events(),
        _events(0),
        PlasticityParameters(rule="hebbian"),
        dt_ms=1,
    )
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert torch.equal(state.weight_mv, weights_before)
    assert torch.equal(state.pre_trace, pre_before)
    assert torch.equal(state.post_trace, post_before)
    assert next_state.weight_mv.data_ptr() != state.weight_mv.data_ptr()
    assert next_state.weight_mv.grad_fn is None


def test_network_uses_pre_update_plastic_weights_then_updates_locally():
    synapses = Synapses(
        n_exc=2,
        n_inh=0,
        source=torch.tensor([0]),
        target=torch.tensor([1]),
        weight_mv=torch.tensor([2.0], dtype=torch.float64),
    )
    parameters = LIFParameters(tau_m_ms=1, rest_mv=0, reset_mv=0, threshold_mv=1, refractory_ms=0)
    network = Network(synapses, parameters, tau_syn_ms=1000)
    neural = network.initial_state()
    plastic = replace(
        initial_plasticity_state(synapses), weight_mv=torch.tensor([0.0], dtype=torch.float64)
    )
    drive = torch.tensor([2.0, 0.0], dtype=torch.float64)
    neural, plastic, spikes = network.step_with_plasticity(
        neural, plastic, drive, PlasticityParameters(rule="fixed"), learning_enabled=False
    )
    assert spikes.tolist() == [True, False]
    neural, plastic, spikes = network.step_with_plasticity(
        neural,
        plastic,
        torch.zeros_like(drive),
        PlasticityParameters(rule="fixed"),
        learning_enabled=False,
    )
    neural, plastic, spikes = network.step_with_plasticity(
        neural,
        plastic,
        torch.zeros_like(drive),
        PlasticityParameters(rule="fixed"),
        learning_enabled=False,
    )
    assert not spikes.any(), "the zero persistent weight, not graph default, controls recurrence"
    assert plastic.weight_mv.item() == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rule": "unknown"},
        {"tau_pre_ms": 0},
        {"tau_post_ms": float("nan")},
        {"eta_hebb_mv": -1},
        {"weight_min_mv": -1},
        {"weight_min_mv": 2, "weight_max_mv": 1},
    ],
)
def test_invalid_plasticity_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        PlasticityParameters(**kwargs)


def test_invalid_plasticity_state_events_and_timestep_are_rejected_without_mutation():
    synapses = _mixed_synapses()
    state = _state(pre=[0, -1, 0])
    with pytest.raises(ValueError, match="nonnegative"):
        update(synapses, state, _events(), _events(), PlasticityParameters(), dt_ms=1)
    state = _state()
    with pytest.raises(ValueError, match="pre_arrivals"):
        update(
            synapses,
            state,
            torch.zeros(3, dtype=torch.float64),
            _events(),
            PlasticityParameters(),
            dt_ms=1,
        )
    with pytest.raises(ValueError, match="dt_ms"):
        update(synapses, state, _events(), _events(), PlasticityParameters(), dt_ms=0)
    assert torch.equal(state.weight_mv, _state().weight_mv)
