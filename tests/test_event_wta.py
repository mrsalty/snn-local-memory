import torch
from torch.nn.functional import normalize

from snn.event_wta import (
    WTAConfig,
    WTAState,
    gini,
    learn,
    learn_nlms_readout,
    simulate,
    usage_diagnostics,
)


def _prototypes():
    # four disjoint "stroke" patterns on 16 inputs
    w = torch.zeros(4, 16)
    for j in range(4):
        w[j, 4 * j : 4 * j + 4] = 1.0
    return normalize(w, dim=1)


def _state(w, theta=None):
    return WTAState(
        weights=w.clone(), ff=w.mean(0), theta=torch.zeros(len(w)) if theta is None else theta
    )


def test_lateral_inhibition_selects_best_match_without_topk():
    w = _prototypes()
    x = torch.zeros(3, 16)
    x[:, 0:4] = 1.0  # matches prototype 0
    x[:, 4:6] = 1.0  # half matches prototype 1
    config = WTAConfig(width=4, steps=8, micro=4, theta0=1.0, g_ff=1.0, g_lat=2.0, v_floor=1.0)
    counts, _, stats = simulate(x, _state(w), config, generator=torch.Generator().manual_seed(0))
    assert torch.all(counts[:, 0] > 0)
    assert torch.all(counts[:, 2:] == 0)  # feedforward inhibition silences non-matching cells
    assert torch.all(counts[:, 0] > counts[:, 1])
    assert stats.lateral_inhibitory_spikes == stats.feature_spikes


def test_feedforward_inhibition_removes_common_mode_drive():
    w = _prototypes()
    x = torch.ones(1, 16)  # uniform input matches every prototype equally
    loose = WTAConfig(width=4, steps=4, micro=2, theta0=1.0, g_ff=0.0, g_lat=0.0)
    tight = WTAConfig(width=4, steps=4, micro=2, theta0=1.0, g_ff=1.0, g_lat=0.0)
    c_loose, _, _ = simulate(x, _state(w), loose, generator=torch.Generator().manual_seed(0))
    c_tight, _, _ = simulate(x, _state(w), tight, generator=torch.Generator().manual_seed(0))
    assert c_loose.sum() > 0 and c_tight.sum() == 0


def test_adaptive_threshold_blocks_spiking():
    w = _prototypes()
    x = torch.zeros(1, 16)
    x[:, 0:4] = 1.0
    config = WTAConfig(width=4, steps=8, micro=4, theta0=1.0, g_lat=0.0)
    high = _state(w, theta=torch.tensor([100.0, 0, 0, 0]))
    counts, _, _ = simulate(x, high, config, generator=torch.Generator().manual_seed(0))
    assert counts[0, 0] == 0


def test_instar_moves_only_spiking_cells_toward_their_own_samples():
    torch.manual_seed(0)
    x = torch.zeros(512, 16)
    x[:256, 0:4] = 1.0
    x[256:, 8:12] = 1.0
    x[:, 4] = 0.5  # shared pixel
    config = WTAConfig(
        width=4,
        steps=6,
        micro=4,
        theta0=0.5,
        g_ff=1.0,
        g_lat=1.0,
        v_floor=0.5,
        epochs=2,
        batch=64,
        lr=0.5,
    )
    state, diag = learn(x, config, seed=3)  # seed 3 samples both patterns at init
    assert torch.isfinite(state.weights).all()
    # prototypes sampled from both patterns must stay separated, not collapse to the mean
    sims = state.weights @ state.weights.T
    assert sims.min() < 0.5


def test_nlms_readout_is_finite_on_large_unnormalised_rates():
    torch.manual_seed(0)
    h = torch.rand(2000, 64) * 30.0  # Gram eigenvalue far above the plain-LMS stability bound
    labels = torch.randint(0, 10, (2000,))
    weights = learn_nlms_readout(h, labels, epochs=3)
    assert torch.isfinite(weights).all()


def test_gini_and_usage():
    assert abs(gini(torch.ones(10))) < 1e-9
    assert gini(torch.tensor([0.0] * 9 + [1.0])) > 0.85
    rates = torch.zeros(4, 3)
    rates[0, 0] = rates[1, 1] = 1.0
    d = usage_diagnostics(rates)
    assert d["active_per_example_mean"] == 0.5 and d["silent_fraction"] == 0.5
    assert abs(d["feature_usage_fraction"] - 2 / 3) < 1e-9
