"""Tests for cross-seed report and pre-registered decision criteria."""

import json

import pytest

from snn.decision import (
    DESCRIPTIVE_METRICS,
    H1_PRIMARY_ARM,
    bootstrap_mean_interval,
    descriptive_intervals,
    evaluate_decision,
    load_seed_results,
    paired_differences,
    seed_metric,
)

ARMS = (
    "no_update",
    "hebbian",
    "stdp",
    "scrambled",
    "shuffled_weights",
    "no_recurrence",
    "recurrence_cut",
)


def _seed_result(
    *,
    window_rate: float = 10.0,
    hebbian: tuple[float, float, float] = (0.8, 0.05, 0.8),
    control_f1: float = 0.2,
    hebbian_secondary: tuple[float, float, float] = (0.8, 0.05, 0.8),
    control_secondary_f1: float = 0.2,
) -> dict:
    p_recovery, p_fpr, p_f1 = hebbian
    s_recovery, s_fpr, s_f1 = hebbian_secondary
    summaries: dict[str, dict[str, float]] = {}
    training: dict[str, dict[str, float]] = {}
    records: list[dict[str, object]] = []
    for arm in ARMS:
        summaries[arm] = {
            "primary_recovery": p_recovery if arm == H1_PRIMARY_ARM else 0.0,
            "primary_fpr": p_fpr if arm == H1_PRIMARY_ARM else 0.0,
            "primary_f1": p_f1 if arm == H1_PRIMARY_ARM else control_f1,
            "primary_exact": 0.0,
            "primary_selectivity_hz": 0.0,
            "secondary_recovery": s_recovery if arm == H1_PRIMARY_ARM else 0.0,
            "secondary_fpr": s_fpr if arm == H1_PRIMARY_ARM else 0.0,
            "secondary_f1": s_f1 if arm == H1_PRIMARY_ARM else control_secondary_f1,
            "mean_exc_rate_hz": 2.0,
            "mean_inh_rate_hz": 0.0,
        }
        training[arm] = {
            "mean_exc_rate_hz": 2.0,
            "mean_inh_rate_hz": 0.0,
            "max_exc_rate_hz": window_rate,
            "max_exc_window_rate_hz": window_rate,
            "ee_weight_at_upper_fraction": 0.0,
        }
        records.append(
            {
                "condition": arm,
                "mean_exc_rate_hz": 2.0,
                "mean_inh_rate_hz": 0.0,
                "max_exc_window_rate_hz": window_rate,
            }
        )
    return {"summaries": summaries, "training": training, "records": records}


def test_bootstrap_mean_interval_is_deterministic_for_a_constant_sample():
    interval = bootstrap_mean_interval([0.2] * 20, n_resamples=400, seed=1007)
    assert interval.lower == interval.upper == 0.2


def test_bootstrap_mean_interval_rejects_bad_inputs():
    with pytest.raises(ValueError):
        bootstrap_mean_interval([])
    with pytest.raises(ValueError):
        bootstrap_mean_interval([float("nan")])
    with pytest.raises(ValueError):
        bootstrap_mean_interval([1.0, 2.0], n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_mean_interval([1.0, 2.0], seed=-1)
    with pytest.raises(ValueError):
        bootstrap_mean_interval([1.0, 2.0], confidence=1.0)


def test_seed_metric_and_paired_differences():
    seeds = [_seed_result(), _seed_result()]
    assert seed_metric(seeds, H1_PRIMARY_ARM, "primary_f1") == [0.8, 0.8]
    differences = paired_differences(seeds, H1_PRIMARY_ARM, "no_update", "primary_f1")
    assert differences == pytest.approx([0.6, 0.6])


def test_decision_all_criteria_met():
    decision = evaluate_decision([_seed_result() for _ in range(20)], n_resamples=400)
    assert decision.h1_supported is True
    assert decision.h2_supported is True
    assert decision.criteria["h1"]["stable"] is True


def test_decision_recovery_below_cutoff_fails_h1():
    seeds = [_seed_result(hebbian=(0.4, 0.05, 0.8)) for _ in range(20)]
    assert evaluate_decision(seeds, n_resamples=400).h1_supported is False


def test_decision_fpr_above_cutoff_fails_h1():
    seeds = [_seed_result(hebbian=(0.8, 0.2, 0.8)) for _ in range(20)]
    assert evaluate_decision(seeds, n_resamples=400).h1_supported is False


def test_decision_f1_margin_failure_fails_h1():
    seeds = [_seed_result(hebbian=(0.8, 0.05, 0.15), control_f1=0.1) for _ in range(20)]
    decision = evaluate_decision(seeds, n_resamples=400)
    assert decision.h1_supported is False
    assert decision.criteria["h1"]["f1_margins"]["no_update"] == pytest.approx(0.05)


def test_decision_no_control_advantage_fails_bootstrap():
    seeds = [_seed_result(hebbian=(0.8, 0.05, 0.2), control_f1=0.2) for _ in range(20)]
    decision = evaluate_decision(seeds, n_resamples=400)
    assert decision.h1_supported is False
    assert decision.criteria["h1"]["bootstrap"]["intervals"]["no_update"]["lower"] == 0.0


def test_decision_instability_fails_h1():
    seeds = [_seed_result() for _ in range(20)]
    seeds[-1] = _seed_result(window_rate=150.0)
    decision = evaluate_decision(seeds, n_resamples=400)
    assert decision.h1_supported is False
    assert decision.criteria["h1"]["stable"] is False


def test_decision_secondary_margin_missing_fails_h2_only():
    seeds = [
        _seed_result(hebbian_secondary=(0.8, 0.05, 0.2), control_secondary_f1=0.2)
        for _ in range(20)
    ]
    decision = evaluate_decision(seeds, n_resamples=400)
    assert decision.h1_supported is True
    assert decision.h2_supported is False


def test_descriptive_intervals_and_load(tmp_path):
    seeds = [_seed_result() for _ in range(3)]
    intervals = descriptive_intervals(seeds, n_resamples=200)
    assert set(intervals) == set(DESCRIPTIVE_METRICS)
    for metric in DESCRIPTIVE_METRICS:
        expected = seed_metric(seeds, H1_PRIMARY_ARM, metric)[0]
        assert intervals[metric]["lower"] == pytest.approx(expected)
        assert intervals[metric]["upper"] == pytest.approx(expected)
    for index in range(3):
        path = tmp_path / f"seed-{100 + index}-summary.json"
        path.write_text(json.dumps({"result": seeds[index]}))
    loaded = load_seed_results(tmp_path)
    assert len(loaded) == 3
    assert loaded[0]["summaries"][H1_PRIMARY_ARM]["primary_recovery"] == 0.8
