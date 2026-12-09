"""The frozen lower-layer cache must reproduce ``layer_input`` exactly, so greedy training
gives the same weights with and without it."""
import torch

import snn.local_joint as lj
import snn.local_std as ls
from snn.local_std import LayerInputCache, StdConfig, layer_input, sampled_dictionary


def _data(n=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.randint(0, 256, (n, 3, 16, 16), generator=g, dtype=torch.uint8)
    labels = torch.randint(10, (n,), generator=g)
    return images, labels


def _lower(images, cfg, depth):
    ws = [sampled_dictionary(images, [], 0, cfg, seed=0)]
    layers = lj.calibrate_stack(images, ws, cfg, seed=0)
    for layer in range(1, depth):
        ws.append(sampled_dictionary(images, layers, layer, cfg, seed=0))
        layers = lj.calibrate_stack(images, ws, cfg, seed=0)
    return layers


def test_cache_matches_layer_input_if_and_analog():
    images, _ = _data()
    for mode in ("if", "analog"):
        cfg = StdConfig(mode=mode, calib_images=64)
        lower = _lower(images, cfg, 2)
        cache = LayerInputCache(images, lower, cfg, chunk=40)
        assert cache.data is not None
        if mode == "if":
            assert cache.data.dtype == torch.uint8
        ids = torch.randperm(len(images), generator=torch.Generator().manual_seed(1))[:17]
        assert torch.equal(cache(ids), layer_input(images[ids], lower, cfg))


def test_cache_falls_back_when_too_large_or_no_lower_layers():
    images, _ = _data()
    cfg = StdConfig(mode="if", calib_images=64)
    ids = torch.arange(5)
    first = LayerInputCache(images, [], cfg)
    assert first.data is None
    assert torch.equal(first(ids), layer_input(images[ids], [], cfg))
    lower = _lower(images, cfg, 1)
    tiny = LayerInputCache(images, lower, cfg, max_bytes=10)
    assert tiny.data is None
    assert torch.equal(tiny(ids), layer_input(images[ids], lower, cfg))


def test_greedy_training_identical_with_and_without_cache(monkeypatch):
    images, labels = _data()
    cfg = StdConfig(mode="if", epochs=2, batch=32, eta=0.03, calib_images=64)
    cached, _, _ = lj.train_greedy_cosine(images, labels, cfg, arm="kp", depth=2, seed=0)

    class NoCache(LayerInputCache):
        def __init__(self, images, lower, cfg, **kw):
            super().__init__(images, lower, cfg, max_bytes=0)

    monkeypatch.setattr(lj, "LayerInputCache", NoCache)
    monkeypatch.setattr(ls, "LayerInputCache", NoCache)
    direct, _, _ = lj.train_greedy_cosine(images, labels, cfg, arm="kp", depth=2, seed=0)
    for a, b in zip(cached, direct, strict=True):
        assert torch.equal(a.w, b.w)
        assert torch.equal(a.mean, b.mean) and torch.equal(a.var, b.var)
