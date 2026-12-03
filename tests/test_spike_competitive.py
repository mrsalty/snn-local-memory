import torch

from snn.spike_competitive import event_features, learn_event_features, learn_spike_readout


def test_event_competition_is_seeded_and_reports_physical_counts():
    x = torch.eye(8, dtype=torch.float64).repeat(4, 1)
    weights = learn_event_features(x, width=8, epochs=1, steps=4, seed=2)
    rates, metrics = event_features(x, weights, steps=8, generator=torch.Generator().manual_seed(3))
    repeat, repeat_metrics = event_features(
        x, weights, steps=8, generator=torch.Generator().manual_seed(3)
    )
    assert torch.equal(rates, repeat)
    assert metrics == repeat_metrics
    assert metrics.input_spikes > 0
    assert metrics.feature_spikes > 0
    assert metrics.inhibitory_spikes > 0
    assert metrics.synaptic_events >= metrics.input_spikes * len(weights)


def test_event_features_can_drive_a_local_spike_readout():
    rates = torch.eye(10, dtype=torch.float64).repeat(16, 1)
    labels = torch.arange(10).repeat(16)
    readout = learn_spike_readout(rates, labels, epochs=40, seed=6)
    assert (rates @ readout).argmax(1).eq(labels).all()
