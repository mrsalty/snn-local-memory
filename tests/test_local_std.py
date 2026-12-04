import torch
from torch.nn.functional import conv2d, cross_entropy, max_pool2d, normalize, one_hot

from snn.cifar_ladder import readout_pool
from snn.linear_probe import logistic_probe
from snn.local_ladder import grid_unpool
from snn.local_std import (
    StdConfig,
    StdLayer,
    activation_grad,
    block_forward,
    build_std_ladder,
    encode_std,
    local_weight_grad,
)


def _setup(side=16, cin=6, kch=12, s=3, batch=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(batch, cin, side, side, generator=g, dtype=torch.float64)
    w = normalize(torch.randn(kch, cin * s * s, generator=g, dtype=torch.float64), dim=1)
    w = w.view(kch, cin, s, s)
    c = conv2d(x, w, padding=s // 2)
    mean, var = c.mean((0, 2, 3)), c.var((0, 2, 3)) * 1.3
    pooled = side // 2
    dim = kch * min(4, pooled) ** 2
    head = torch.randn(dim, 10, generator=g, dtype=torch.float64) * 0.3
    f_mu = torch.randn(dim, generator=g, dtype=torch.float64) * 0.1
    f_sd = torch.rand(dim, generator=g, dtype=torch.float64) + 0.5
    y = torch.randint(10, (batch,), generator=g)
    return x, w, mean, var, head, f_mu, f_sd, y


def test_transport_update_equals_exact_local_head_gradient():
    """Single layer, B = H^T: the three-factor update is the exact gradient of the local
    head's cross-entropy w.r.t. W (normalisation statistics held constant)."""
    for side in (8, 16):
        x, w, mean, var, head, f_mu, f_sd, y = _setup(side=side)
        # local rule
        yp, z, idx = block_forward(x, w, mean, var, "analog", 4, 2.0)
        fs = (readout_pool(yp) - f_mu) / f_sd
        e = (fs @ head).softmax(1) - one_hot(y, 10).double()
        d_y = grid_unpool((e @ head.T) / f_sd, yp.shape[-1], w.shape[0])
        local = local_weight_grad(x, w, z, idx, d_y, var, "analog", 2.0) / len(x)
        # autograd of the same local objective
        wa = w.clone().requires_grad_(True)
        za = (conv2d(x, wa, padding=1) - mean[None, :, None, None]) / (
            var[None, :, None, None] + 1e-5).sqrt()
        fa = (readout_pool(max_pool2d(za.clamp_min(0), 2)) - f_mu) / f_sd
        cross_entropy(fa @ head, y).backward()
        torch.testing.assert_close(local, wa.grad, rtol=1e-9, atol=1e-12)


def test_if_surrogate_matches_clipped_relu_gradient():
    x, w, mean, var, head, f_mu, f_sd, y = _setup()
    theta = 2.0
    _, z, _ = block_forward(x, w, mean, var, "if", 4, theta)
    za = z.clone().requires_grad_(True)
    (za / theta).clamp(0, 1).sum().backward()
    torch.testing.assert_close(activation_grad(z, "if", theta), za.grad)


def test_ladder_runs_and_kp_aligns_dfa_does_not():
    g = torch.Generator().manual_seed(1)
    imgs = torch.randint(0, 256, (600, 3, 32, 32), generator=g, dtype=torch.uint8)
    labels = torch.randint(10, (600,), generator=g)
    # make labels learnable: brighten class-dependent quadrant
    for c in range(10):
        imgs[labels == c, c % 3, : 8 + c, :] = 255
    cfg = StdConfig(epochs=2, batch=64, calib_images=300)
    out = {}
    for arm in ("kp_std", "dfa_std", "sampled_std"):
        layers, infos = build_std_ladder(imgs, labels, cfg, arm=arm, depth=2, seed=0)
        assert all(isinstance(v, StdLayer) for v in layers)
        feats = encode_std(imgs[:50], layers, cfg, mode="if")
        assert feats.shape == (50, 256 * 16 + 256 * 16)
        assert torch.isfinite(feats.float()).all()
        out[arm] = infos
    # 20 steps only: KP's B has started to align with H, DFA's has not
    kp, dfa = (out[a][0]["feedback_head_cosine"] for a in ("kp_std", "dfa_std"))
    assert kp > 0.08 and abs(dfa) < 0.05


def test_logistic_probe_fits_separable_data():
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(10, 20, generator=g) * 3
    y = torch.randint(10, (2000,), generator=g)
    h = centers[y] + torch.randn(2000, 20, generator=g)
    r = logistic_probe(h[:1500], y[:1500], {"val": (h[1500:], y[1500:])}, max_iter=200)
    assert r["val"] > 95 and r["train"] > 95
    assert len(r["per_lambda"]) == 3
