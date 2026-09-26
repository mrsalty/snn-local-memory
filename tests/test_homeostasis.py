"""Homeostatic synaptic scaling (Turrigiano fixed-norm form) mechanics."""

import pytest
import torch

from snn import Synapses, synaptic_scaling_ee
from snn.experiment import ExperimentConfig


def _ee_synapses() -> Synapses:
    """Three E cells (0,1,2) and one I cell (3); E->E targets each get two afferents."""

    return Synapses(
        n_exc=3,
        n_inh=1,
        source=torch.tensor([1, 2, 0, 2, 0, 1, 0]),
        target=torch.tensor([0, 0, 1, 1, 2, 2, 3]),
        weight_mv=torch.tensor([0.5, 0.5, 0.5, 1.5, 0.5, 0.5, 2.0], dtype=torch.float64),
    )


def test_scaling_rescales_each_excitatory_target_to_the_target_budget():
    synapses = _ee_synapses()
    scaled = synaptic_scaling_ee(synapses, synapses.weight_mv, target_mv=1.0)
    assert scaled[-1].item() == pytest.approx(2.0)  # E->I edge untouched
    for target in range(3):
        mask = (synapses.target == target) & (synapses.source < 3)
        assert float(scaled[mask].sum()) == pytest.approx(1.0)
    assert scaled[2].item() == pytest.approx(0.25)  # target 1: 0.5 -> 0.25
    assert scaled[3].item() == pytest.approx(0.75)  # target 1: 1.5 -> 0.75


def test_scaling_is_pure_deterministic_and_only_touches_plastic_ee_edges():
    synapses = _ee_synapses()
    before = synapses.weight_mv.clone()
    rng_before = torch.random.get_rng_state().clone()
    first = synaptic_scaling_ee(synapses, before, target_mv=1.0)
    second = synaptic_scaling_ee(synapses, before, target_mv=1.0)
    assert torch.equal(first, second)
    assert torch.equal(synapses.weight_mv, before)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert first[6].item() == pytest.approx(2.0)


def test_scaling_leaves_a_zero_budget_target_unchanged_and_finite():
    synapses = _ee_synapses()
    weights = synapses.weight_mv.clone()
    weights[4] = 0.0
    weights[5] = 0.0
    scaled = synaptic_scaling_ee(synapses, weights, target_mv=1.0)
    assert torch.isfinite(scaled).all()
    assert scaled[4].item() == 0.0 and scaled[5].item() == 0.0


def test_scaling_respects_bound_budget_each_target():
    synapses = _ee_synapses()
    # An unreachable target forces the clamp to re-tighten the norms.
    scaled = synaptic_scaling_ee(
        synapses, synapses.weight_mv, target_mv=1000.0, min_mv=0.0, max_mv=8.0
    )
    assert torch.all(scaled <= 8.0)
    assert torch.isfinite(scaled).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_mv": 0.0},
        {"target_mv": -1.0},
        {"target_mv": float("nan")},
        {"target_mv": 1.0, "min_mv": -0.1},
        {"target_mv": 1.0, "min_mv": 2.0, "max_mv": 1.0},
    ],
)
def test_scaling_rejects_invalid_arguments(kwargs):
    synapses = _ee_synapses()
    with pytest.raises(ValueError):
        synaptic_scaling_ee(synapses, synapses.weight_mv, **kwargs)


def test_experiment_config_defaults_and_valid_homeostatic_setting():
    assert ExperimentConfig().homeostatic_scaling is False
    assert ExperimentConfig().ee_l1_target_mv == pytest.approx(20.0)
    config = ExperimentConfig(homeostatic_scaling=True, ee_l1_target_mv=20.0)
    assert config.homeostatic_scaling is True


@pytest.mark.parametrize("target_mv", [0.0, -1.0, 8.0 * 40 + 1])
def test_experiment_config_rejects_invalid_homeostatic_target(target_mv):
    with pytest.raises(ValueError, match="ee_l1_target_mv"):
        ExperimentConfig(homeostatic_scaling=True, ee_l1_target_mv=target_mv)


@pytest.mark.parametrize("eta", [float("nan"), float("inf"), -0.01])
def test_experiment_config_rejects_invalid_covariance_settings(eta):
    with pytest.raises(ValueError, match="eta_covariance"):
        ExperimentConfig(covariance_learning=True, eta_covariance_mv=eta)


def test_covariance_and_homeostasis_are_separate_experiments():
    with pytest.raises(ValueError, match="separate mechanisms"):
        ExperimentConfig(covariance_learning=True, homeostatic_scaling=True)


@pytest.mark.parametrize("eta", [float("nan"), float("inf"), -0.01])
def test_experiment_config_rejects_invalid_selective_inhibition_learning_rates(eta):
    with pytest.raises(ValueError, match="eta_ei"):
        ExperimentConfig(selective_inhibition_learning=True, eta_ei_mv=eta)
    with pytest.raises(ValueError, match="eta_ie_release"):
        ExperimentConfig(selective_inhibition_learning=True, eta_ie_release_mv=eta)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ei_weight_mv": -0.1},
        {"ei_weight_mv": 8.0, "ei_weight_max_mv": 7.9},
        {"inhibitory_weight_mv": 0.1},
    ],
)
def test_experiment_config_rejects_invalid_ei_circuit_signs(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)
