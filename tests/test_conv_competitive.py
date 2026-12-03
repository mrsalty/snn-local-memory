import torch
from torch.nn.functional import normalize

from snn.conv_competitive import (
    competitive_activity,
    encode,
    learn_dictionary,
    mean_trace,
    nlms_readout,
    onoff_probabilities,
    random_filters,
    sample_patches,
)


def test_flat_images_emit_no_spikes_and_on_off_are_disjoint():
    flat = torch.full((2, 28, 28), 0.7)
    flat_probability = onoff_probabilities(flat)
    # borders see zero padding; interior of a flat image carries no contrast
    assert flat_probability[:, :, 2:-2, 2:-2].abs().max() < 1e-4
    image = torch.zeros(1, 28, 28)
    image[0, 10:18, 13:15] = 1.0
    probability = onoff_probabilities(image)
    assert probability.shape == (1, 2, 28, 28)
    assert ((probability >= 0) & (probability <= 1)).all()
    assert (probability[:, 0] * probability[:, 1]).max() == 0
    assert probability[0, 0, 14, 13] > 0 and probability[0, 1, 14, 11] > 0


def test_kwta_keeps_at_most_k_units_per_location_and_silent_where_no_input():
    weights = random_filters(16, seed=0)
    trace = torch.zeros(1, 2, 28, 28)
    trace[0, :, 5:10, 5:10] = weights[3]  # exact copy of prototype 3 centred at (7, 7)
    activity = competitive_activity(trace, weights, winners=4)
    assert ((activity > 0).sum(1) <= 4).all()
    assert activity[0, :, 20, 20].abs().sum() == 0
    assert activity[0, :, 7, 7].argmax() == 3


def _bars(n, generator):
    images = torch.zeros(n, 28, 28)
    for i in range(n):
        r, c = torch.randint(4, 24, (2,), generator=generator).tolist()
        if i % 2:
            images[i, r, c - 3 : c + 3] = 1.0
        else:
            images[i, r - 3 : r + 3, c] = 1.0
    return images


def test_winner_only_dictionary_improves_patch_quantisation_over_sampled_init():
    images = _bars(200, torch.Generator().manual_seed(0))
    kwargs = dict(width=8, patches=20_000, batch=500, seed=0)
    learned, stats = learn_dictionary(images, passes=2, **kwargs)
    sampled, _ = learn_dictionary(images, passes=0, **kwargs)
    assert learned.shape == sampled.shape == (8, 2, 5, 5)
    assert torch.allclose(learned.flatten(1).norm(dim=1), torch.ones(8), atol=1e-5)
    assert stats["never_won"] == 0
    generator = torch.Generator().manual_seed(9)
    probability = onoff_probabilities(_bars(100, generator))
    evidence = mean_trace(probability, steps=8, decay=0.8, generator=generator)
    patches = normalize(sample_patches(evidence, 5000, generator), dim=1)
    patches = patches[patches.norm(dim=1) > 0]

    def quality(weights):
        return float((patches @ weights.flatten(1).T).amax(1).mean())

    assert quality(learned) > quality(sampled) + 0.02


def test_encode_pools_to_expected_widths():
    images = _bars(8, torch.Generator().manual_seed(1))
    features, stats = encode(images, random_filters(8, seed=0), winners=2, pools=(14, 7), steps=2)
    assert features[14].shape == (8, 8 * 4) and features[7].shape == (8, 8 * 16)
    assert stats.input_spikes > 0


def test_nlms_is_stable_where_plain_lms_diverges():
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(10).repeat(50)
    centres = 5 * torch.randn(10, 200, generator=generator)
    h = centres[labels] + torch.randn(500, 200, generator=generator)
    weights = nlms_readout(h, labels, epochs=30)
    assert torch.isfinite(weights).all()
    assert ((h @ weights).argmax(1) == labels).float().mean() > 0.9
    plain = torch.zeros(200, 10)
    targets = torch.nn.functional.one_hot(labels, 10).float()
    for _ in range(5):
        plain += h.T @ (targets - h @ plain) / len(h)
    assert not torch.isfinite(plain).all() or plain.abs().max() > 1e6



def test_softmax_delta_readout_is_finite_at_large_rate_and_learns():
    generator = torch.Generator().manual_seed(1)
    labels = torch.randint(10, (2000,), generator=generator)
    centres = torch.randn(10, 50, generator=generator)
    h = centres[labels] + 2 * torch.randn(2000, 50, generator=generator)
    weights = nlms_readout(h, labels, lr=32.0, softmax=True, epochs=5)
    assert torch.isfinite(weights).all()
    assert ((h @ weights).argmax(1) == labels).float().mean() > 0.8
