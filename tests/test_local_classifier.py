import torch

from snn.local_classifier import (
    features,
    learn_features,
    learn_readout,
    learn_spike_features,
    spike_features,
    spike_rates,
)


def test_local_classifier_learns_labels_without_autograd():
    x = torch.eye(10, dtype=torch.float64).repeat(20, 1)
    labels = torch.arange(10).repeat(20)
    encoder = learn_features(x.requires_grad_(), width=20, epochs=2)
    h = features(x, encoder, winners=4)
    readout = learn_readout(h, labels, epochs=30)
    assert (h @ readout).argmax(1).eq(labels).all()
    assert not encoder.requires_grad and not readout.requires_grad
    assert torch.count_nonzero(h, dim=1).max() <= 4


def test_if_rate_bridge_has_bounded_quantization_error():
    h = torch.tensor([[0.0, 0.123, 0.5, 1.0]], dtype=torch.float64)
    rates = spike_rates(h, steps=32)
    assert torch.all(h - rates >= -1e-12)
    assert torch.all(h - rates < 1 / 32 + 1e-12)


def test_spike_encoder_is_seeded_sparse_and_changes_with_learning():
    x = torch.eye(8, dtype=torch.float64).repeat(8, 1)
    learned = learn_spike_features(x, width=8, epochs=2, steps=4, seed=7)
    initial = learn_spike_features(x, width=8, epochs=0, steps=4, seed=7)
    first = spike_features(
        x, learned, winners=3, steps=8, generator=torch.Generator().manual_seed(8)
    )
    second = spike_features(
        x, learned, winners=3, steps=8, generator=torch.Generator().manual_seed(8)
    )
    assert torch.equal(first, second)
    assert torch.count_nonzero(first, dim=1).max() <= 3
    assert not torch.equal(learned, initial)
