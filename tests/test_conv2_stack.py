import torch
from torch.nn.functional import normalize, unfold

from snn.conv2_stack import (
    encode_stack,
    learn_layer2,
    mean_layer2_trace,
    random_layer2,
    sum_pool_grid,
)
from snn.conv_competitive import (
    competitive_activity,
    encode,
    learn_dictionary,
    onoff_probabilities,
    random_filters,
    spike_traces,
)


def _bars(n, generator):
    images = torch.zeros(n, 28, 28)
    for i in range(n):
        r, c = torch.randint(5, 23, (2,), generator=generator).tolist()
        kind = i % 3
        if kind == 0:
            images[i, r, c - 4 : c + 4] = 1.0
        elif kind == 1:
            images[i, r - 4 : r + 4, c] = 1.0
        else:  # corner: two layer-1 orientations meeting -> a layer-2 conjunction
            images[i, r, c : c + 5] = 1.0
            images[i, r : r + 5, c] = 1.0
    return images


def test_analog_traces_are_the_expectation_and_spiking_default_is_unchanged():
    p = onoff_probabilities(_bars(3, torch.Generator().manual_seed(0)), gain=3.0)
    analog = spike_traces(p, steps=3, decay=0.5, generator=None, analog=True)
    traces = [t.clone() for t, _ in analog]
    assert torch.allclose(traces[-1], p * (1 + 0.5 + 0.25))
    spiking = spike_traces(p, steps=3, decay=0.5, generator=torch.Generator().manual_seed(4))
    a = [t.clone() for t, _ in spiking]
    generator = torch.Generator().manual_seed(4)
    manual = torch.zeros_like(p)
    for _ in range(3):
        manual = 0.5 * manual + (torch.rand(p.shape, generator=generator) < p).float()
    assert torch.equal(a[-1], manual)
    assert set(a[-1].unique().tolist()) - {0.0} and not torch.equal(a[-1], traces[-1])


def test_layer2_kwta_on_128_channel_3x3_patches():
    weights = random_layer2(16, 128, seed=0)
    s = torch.zeros(1, 128, 14, 14)
    s[0, :, 4:7, 4:7] = 2.5 * weights[5]  # scaled copy of prototype 5 centred at (5, 5)
    activity = competitive_activity(s, weights, winners=4)
    assert activity.shape == (1, 16, 14, 14)
    assert ((activity > 0).sum(1) <= 4).all()
    assert activity[0, :, 5, 5].argmax() == 5
    assert activity[0, :, 12, 12].abs().sum() == 0  # no input -> silent
    assert torch.allclose(activity[0, :, 5, 5].norm(), torch.tensor(1.0))


def test_learned_layer2_beats_its_sampled_initialisation_on_patch_quantisation():
    images = _bars(300, torch.Generator().manual_seed(1))
    w1, _ = learn_dictionary(images, width=8, patches=10_000, passes=1, batch=500, gain=3.0)
    kwargs = dict(width=6, k1=2, images_per_pass=300, patches_per_image=20, batch=200,
                  steps=4, seed=0)
    learned, stats = learn_layer2(images, w1, passes=2, **kwargs)
    sampled, none = learn_layer2(images, w1, passes=0, **kwargs)
    assert learned.shape == sampled.shape == (6, 8, 3, 3)
    assert torch.allclose(learned.flatten(1).norm(dim=1), torch.ones(6), atol=1e-5)
    assert none["never_won"] is None and stats["never_won"] is not None
    assert stats["nonempty_patches_used"] > 0
    assert sum(stats["win_histogram"]) == stats["nonempty_patches_used"]
    held_out = _bars(60, torch.Generator().manual_seed(7))
    s = mean_layer2_trace(held_out, w1, k1=2, steps=4, decay=0.8, gain=3.0,
                          generator=torch.Generator().manual_seed(3))
    patches = unfold(s, 3, padding=1).permute(0, 2, 1).reshape(-1, 8 * 9)
    patches = normalize(patches[patches.norm(dim=1) > 0], dim=1)

    def quality(weights):
        return float((patches @ weights.flatten(1).T).amax(1).mean())

    assert quality(learned) > quality(sampled) + 0.01


def test_encode_stack_matches_layer1_encoder_and_shapes():
    images = _bars(10, torch.Generator().manual_seed(2))
    w1 = random_filters(8, seed=0)
    layer2 = {"a": random_layer2(6, 8, seed=1), "b": random_layer2(5, 8, seed=2)}
    l1, l2, stats = encode_stack(images, w1, layer2, k1=2, k2s=(2, 3), grids=(2, 4),
                                 steps=3, seed=5, dtype=torch.float32)
    reference, _ = encode(images, w1, winners=2, pools=(7,), steps=3, gain=3.0, seed=5)
    assert torch.allclose(l1, reference[7], atol=1e-5)  # identical spikes and layer 1
    assert l2[("a", 2, 2)].shape == (10, 6 * 4) and l2[("b", 3, 4)].shape == (10, 5 * 16)
    summary = stats.summary(8)
    assert summary["input_spikes_per_image"] > 0
    assert 0 < summary["l2_a_k2"]["active_units_per_active_location"] <= 2 * 3  # union over 3 steps
    assert summary["l2_a_k2"]["max_usage_share"] > 0
    assert sum(summary["l2_a_k2"]["usage_sorted"]) > 0
    analog, _, _ = encode_stack(images, w1, layer2, k1=2, k2s=(2,), grids=(2,), steps=3,
                                seed=5, analog=True, dtype=torch.float32)
    again, _, _ = encode_stack(images, w1, layer2, k1=2, k2s=(2,), grids=(2,), steps=3,
                               seed=9, analog=True, dtype=torch.float32)
    assert torch.equal(analog, again)  # analog input is deterministic


def test_sum_pool_grid_preserves_mass_on_divisible_grids():
    maps = torch.rand(2, 3, 14, 14)
    assert torch.allclose(sum_pool_grid(maps, 2).sum(1), maps.sum((1, 2, 3)), atol=1e-4)
    assert sum_pool_grid(maps, 4).shape == (2, 3 * 16)


def test_sum_pool_grid_equals_pytorch_adaptive_bins_times_area():
    maps = torch.rand(2, 3, 14, 14)
    expected = torch.nn.functional.adaptive_avg_pool2d(maps, 4) * 16  # bins of 4, overlap 1
    assert torch.allclose(sum_pool_grid(maps, 4), expected.flatten(1), atol=1e-4)
