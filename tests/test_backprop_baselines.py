import torch

from snn.backprop_baselines import CosineTopK, cnn1, cnn2, cnn2_wta, mlp_512, onoff
from snn.conv_competitive import competitive_activity


def test_shapes_and_params():
    x = torch.rand(3, 28, 28)
    assert mlp_512()(x).shape == (3, 10)
    h = onoff(x)
    assert h.shape == (3, 2, 28, 28)
    for model in (cnn1(), cnn2(), cnn2_wta(), cnn2_wta(grad="st")):
        assert model(h).shape == (3, 10)
    assert sum(p.numel() for p in cnn1()[0].parameters()) == 128 * 50 + 128


def test_cosine_topk_matches_local_rule_forward():
    torch.manual_seed(0)
    layer = CosineTopK(2, 16, 5, 4)
    x = onoff(torch.rand(2, 28, 28))
    w = torch.nn.functional.normalize(layer.weight.flatten(1), dim=1).view_as(layer.weight)
    expected = competitive_activity(x, w.detach(), 4)
    got = layer(x).detach()
    assert torch.allclose(got, expected, atol=1e-4)
    active = (got > 0).sum(1)
    assert int(active.max()) <= 4


def test_gradient_variants():
    torch.manual_seed(0)
    x = torch.rand(2, 2, 12, 12) + 0.1  # positive input: every filter has relu(cos) > 0 somewhere
    for grad, expect_dense in (("hard", False), ("st", True)):
        layer = CosineTopK(2, 16, 3, 2, grad)
        layer(x).mul(torch.randn(2, 16, 12, 12)).sum().backward()
        g = layer.weight.grad.flatten(1).norm(dim=1)
        assert torch.isfinite(g).all()
        assert (g > 0).sum() > 0
        if expect_dense:
            assert (g > 0).all()
