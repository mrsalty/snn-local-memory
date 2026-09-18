"""Analytical and behavioral tests of independent neurons, not memory tests."""

import math
from dataclasses import replace

import pytest
import torch

from snn import LIFParameters, LIFState, initial_state, step


def test_rest_is_a_fixed_point_and_inputs_are_not_mutated():
    p = LIFParameters()
    original = initial_state(4, p)
    voltage_before = original.voltage_mv.clone()
    counter_before = original.refractory_steps_left.clone()
    drive = torch.zeros(4, dtype=torch.float64)
    state = original
    for _ in range(100):
        state, spikes = step(state, drive, p)
        assert not spikes.any()
    torch.testing.assert_close(state.voltage_mv, voltage_before, rtol=0, atol=0)
    torch.testing.assert_close(original.voltage_mv, voltage_before, rtol=0, atol=0)
    torch.testing.assert_close(original.refractory_steps_left, counter_before)
    assert state.voltage_mv.data_ptr() != original.voltage_mv.data_ptr()
    assert state.refractory_steps_left.data_ptr() != original.refractory_steps_left.data_ptr()
    assert torch.equal(drive, torch.zeros_like(drive))


@pytest.mark.parametrize("offset", [-10.0, 10.0])
@pytest.mark.parametrize("dt", [0.25, 1.0, 2.0])
def test_passive_leak_matches_continuous_solution_at_one_time_constant(offset, dt):
    p = LIFParameters(dt_ms=dt)
    state = initial_state(1, p)
    state = replace(state, voltage_mv=state.voltage_mv + offset)
    for _ in range(round(p.tau_m_ms / dt)):
        state, spikes = step(state, torch.zeros_like(state.voltage_mv), p)
        assert not spikes.any()
    expected = torch.tensor([p.rest_mv + offset / math.e], dtype=torch.float64)
    torch.testing.assert_close(state.voltage_mv, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("drive_value", [-10.0, 10.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_constant_subthreshold_drive_approaches_correct_equilibrium(drive_value, dtype):
    p = LIFParameters()
    state = initial_state(1, p, dtype=dtype)
    drive = torch.full_like(state.voltage_mv, drive_value)
    for _ in range(400):
        state, spikes = step(state, drive, p)
        assert not spikes.any()
    assert state.voltage_mv.dtype == dtype
    assert state.voltage_mv.item() == pytest.approx(p.rest_mv + drive_value, abs=1e-4)


def test_threshold_equality_fires_and_hard_resets():
    # A half-decay step from zero towards 2 reaches exactly 1.
    p = LIFParameters(
        dt_ms=math.log(2), tau_m_ms=1, rest_mv=0, reset_mv=0, threshold_mv=1, refractory_ms=0
    )
    state, spikes = step(initial_state(1, p), torch.tensor([2.0], dtype=torch.float64), p)
    assert spikes.tolist() == [True]
    assert spikes.dtype == torch.bool
    assert state.voltage_mv.item() == 0


@pytest.mark.parametrize("dt", [0.25, 0.5, 1.0])
def test_first_spike_and_interspike_interval_match_analytical_prediction(dt):
    p = LIFParameters(dt_ms=dt)
    drive = torch.tensor([25.0], dtype=torch.float64)
    state = initial_state(1, p)
    event_times = []
    for tick in range(round(150 / dt)):
        state, spikes = step(state, drive, p)
        if spikes.item():
            event_times.append((tick + 1) * dt)
    continuous_first = p.tau_m_ms * math.log(25 / 10)
    assert continuous_first <= event_times[0] < continuous_first + dt
    expected_isi = p.refractory_ms + math.ceil(continuous_first / dt) * dt
    assert len(event_times) > 3
    assert all(
        b - a == pytest.approx(expected_isi)
        for a, b in zip(event_times, event_times[1:], strict=False)
    )


@pytest.mark.parametrize("refractory_ms", [0.0, 1.0, 2.0])
def test_refractory_clamps_exactly_the_following_full_intervals(refractory_ms):
    p = LIFParameters(refractory_ms=refractory_ms)
    state = initial_state(1, p)
    huge_drive = torch.tensor([1000.0], dtype=torch.float64)
    state, spikes = step(state, huge_drive, p)
    assert spikes.item()
    for _ in range(int(refractory_ms)):
        state, spikes = step(state, huge_drive, p)
        assert not spikes.item()
        assert state.voltage_mv.item() == p.reset_mv
    state, spikes = step(state, huge_drive, p)
    assert spikes.item()


def test_input_during_refractory_is_discarded_and_not_stored():
    p = LIFParameters()
    state, _ = step(initial_state(1, p), torch.tensor([1000.0], dtype=torch.float64), p)
    for _ in range(2):
        state, spikes = step(state, torch.tensor([1000.0], dtype=torch.float64), p)
        assert not spikes.item()
    state, spikes = step(state, torch.zeros(1, dtype=torch.float64), p)
    assert not spikes.item()
    assert state.voltage_mv.item() == p.rest_mv


def test_nonrest_reset_is_used_and_then_leaks_towards_rest():
    p = LIFParameters(reset_mv=-70)
    state, spikes = step(initial_state(1, p), torch.tensor([1000.0], dtype=torch.float64), p)
    assert spikes.item() and state.voltage_mv.item() == -70
    for _ in range(p.refractory_steps):
        state, _ = step(state, torch.zeros(1, dtype=torch.float64), p)
        assert state.voltage_mv.item() == -70
    state, _ = step(state, torch.zeros(1, dtype=torch.float64), p)
    assert -70 < state.voltage_mv.item() < p.rest_mv


def test_batch_matches_individual_neurons_and_repeated_runs_exactly():
    p = LIFParameters()
    drive = torch.tensor([-5.0, 10.0, 25.0, 1000.0], dtype=torch.float64)

    def trajectory(input_drive):
        state = initial_state(input_drive.numel(), p)
        voltages, events = [], []
        for tick in range(80):
            current = input_drive if tick < 40 else torch.zeros_like(input_drive)
            state, spikes = step(state, current, p)
            voltages.append(state.voltage_mv)
            events.append(spikes)
        return torch.stack(voltages), torch.stack(events)

    voltages, events = trajectory(drive)
    repeat_voltages, repeat_events = trajectory(drive)
    assert torch.equal(voltages, repeat_voltages)
    assert torch.equal(events, repeat_events)
    for index in range(drive.numel()):
        single_voltage, single_events = trajectory(drive[index : index + 1])
        assert torch.equal(voltages[:, index : index + 1], single_voltage)
        assert torch.equal(events[:, index : index + 1], single_events)


@pytest.mark.parametrize(
    "field,value",
    [
        ("dt_ms", 0),
        ("dt_ms", -1),
        ("tau_m_ms", 0),
        ("tau_m_ms", float("nan")),
        ("threshold_mv", float("inf")),
        ("threshold_mv", -65),
        ("reset_mv", -50),
        ("refractory_ms", -1),
        ("refractory_ms", 2.5),
    ],
)
def test_invalid_parameters_are_rejected(field, value):
    with pytest.raises(ValueError):
        LIFParameters(**{field: value})


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_population_sizes_are_rejected(size):
    with pytest.raises(ValueError, match="positive integer"):
        initial_state(size, LIFParameters())


def test_unsupported_dtype_is_rejected():
    with pytest.raises(ValueError, match="dtype"):
        initial_state(1, LIFParameters(), dtype=torch.float16)


@pytest.mark.parametrize(
    "bad_drive",
    [
        torch.tensor(10.0, dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float32),
        torch.tensor([float("nan")], dtype=torch.float64),
        torch.tensor([float("inf")], dtype=torch.float64),
    ],
)
def test_invalid_drives_cannot_broadcast_or_poison_state(bad_drive):
    p = LIFParameters()
    state = initial_state(1, p)
    with pytest.raises(ValueError):
        step(state, bad_drive, p)
    assert state.voltage_mv.item() == p.rest_mv


@pytest.mark.parametrize(
    "voltage,counter",
    [
        (-50.0, 0),
        (float("nan"), 0),
        (-65.0, -1),
        (-65.0, 3),
        (-60.0, 1),
    ],
)
def test_invalid_state_is_rejected(voltage, counter):
    p = LIFParameters()
    state = LIFState(torch.tensor([voltage], dtype=torch.float64), torch.tensor([counter]))
    with pytest.raises(ValueError):
        step(state, torch.zeros(1, dtype=torch.float64), p)


@pytest.mark.parametrize("differentiable", ["voltage", "drive"])
def test_autograd_inputs_are_rejected(differentiable):
    p = LIFParameters()
    state = initial_state(1, p)
    drive = torch.zeros(1, dtype=torch.float64)
    if differentiable == "voltage":
        state.voltage_mv.requires_grad_()
    else:
        drive.requires_grad_()
    with pytest.raises(ValueError, match="autograd"):
        step(state, drive, p)


def test_step_does_not_change_global_rng_or_build_a_graph():
    p = LIFParameters()
    rng_before = torch.random.get_rng_state().clone()
    state, spikes = step(initial_state(1, p), torch.zeros(1, dtype=torch.float64), p)
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert state.voltage_mv.grad_fn is None
    assert not state.voltage_mv.requires_grad
    assert spikes.grad_fn is None
