import torch
from torch.nn.functional import conv2d, cross_entropy, max_pool2d, normalize, one_hot

from snn.cifar import onoff
from snn.cifar_ladder import readout_pool
from snn.local_joint import (
    epoch_batches,
    init_state,
    sampled_stack,
    train_greedy_cosine,
    train_joint,
)
from snn.local_ladder import grid_unpool
from snn.local_std import StdConfig, block_forward, code_input, local_weight_grad
from snn.local_step2d import (
    BETA,
    init_state_obj,
    joint_ema_step,
    layer_step_obj,
    sim_loss_grad,
    sim_matrix,
    sim_target,
    train_greedy_obj,
    train_joint_ema,
)


def _data(n=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.randint(0, 256, (n, 3, 32, 32), generator=g, dtype=torch.uint8)
    labels = torch.randint(10, (n,), generator=g)
    for c in range(10):
        imgs[labels == c, c % 3, : 8 + c, :] = 255
    return imgs, labels


def _cfg(epochs=2):
    return StdConfig(mode="if", epochs=epochs, batch=64, eta=0.03, calib_images=200)


def _sim_autograd(x, t):
    s = sim_matrix(x)
    return ((s - sim_target(t, dtype=x.dtype)) ** 2).mean()


def test_sim_target_values():
    t = torch.tensor([0, 0, 3])
    s = sim_target(t, dtype=torch.float64)
    torch.testing.assert_close(s[0, 1], torch.tensor(1.0, dtype=torch.float64))
    torch.testing.assert_close(s[0, 2], torch.tensor(-1 / 9, dtype=torch.float64))


def test_sim_gradient_matches_autograd_float64():
    g = torch.Generator().manual_seed(0)
    for b, f in ((7, 5), (16, 48), (32, 300)):
        x = torch.randn(b, f, generator=g, dtype=torch.float64) * 2 + 0.3
        t = torch.randint(4, (b,), generator=g)
        loss, d_x = sim_loss_grad(x, t)
        xa = x.clone().requires_grad_(True)
        la = _sim_autograd(xa, t)
        la.backward()
        torch.testing.assert_close(loss, la.detach(), rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(d_x, xa.grad, rtol=1e-8, atol=1e-12)


def test_predsim_layer_update_equals_autograd_of_single_layer_loss():
    """Single layer, B = H^T, float64, analog, statistics constant: the local predsim
    update equals autograd of (1 - beta) CE + beta L_sim w.r.t. the layer's filters."""
    g = torch.Generator().manual_seed(3)
    for side in (8, 16):
        b, cin, kch, s = 9, 6, 12, 3
        x = torch.rand(b, cin, side, side, generator=g, dtype=torch.float64)
        w = normalize(torch.randn(kch, cin * s * s, generator=g, dtype=torch.float64), dim=1)
        w = w.view(kch, cin, s, s)
        c = conv2d(x, w, padding=1)
        mean, var = c.mean((0, 2, 3)), c.var((0, 2, 3)) * 1.3
        dim = kch * min(4, side // 2) ** 2
        head = torch.randn(dim, 10, generator=g, dtype=torch.float64) * 0.3
        f_mu = torch.randn(dim, generator=g, dtype=torch.float64) * 0.1
        f_sd = torch.rand(dim, generator=g, dtype=torch.float64) + 0.5
        y = torch.randint(3, (b,), generator=g)
        yp, z, idx = block_forward(x, w, mean, var, "analog", 4, 2.0)
        fs = (readout_pool(yp) - f_mu) / f_sd
        e = (fs @ head).softmax(1) - one_hot(y, 10).double()
        _, d_sim = sim_loss_grad(fs, y)
        d_fs = (1 - BETA) * (e @ head.T) + BETA * b * d_sim
        d_y = grid_unpool(d_fs / f_sd, yp.shape[-1], kch)
        local = local_weight_grad(x, w, z, idx, d_y, var, "analog", 2.0) / b
        wa = w.clone().requires_grad_(True)
        za = (conv2d(x, wa, padding=1) - mean[None, :, None, None]) / (
            var[None, :, None, None] + 1e-5).sqrt()
        fa = (readout_pool(max_pool2d(za.clamp_min(0), 2)) - f_mu) / f_sd
        loss = (1 - BETA) * cross_entropy(fa @ head, y) + BETA * _sim_autograd(fa, y)
        loss.backward()
        torch.testing.assert_close(local, wa.grad, rtol=1e-8, atol=1e-12)


def test_frozenhead_head_fixed_and_feedback_is_its_transpose():
    imgs, labels = _data(128)
    cfg = _cfg()
    w0 = normalize(torch.randn(256, 6 * 25), dim=1).view(256, 6, 5, 5)
    st = init_state_obj(w0, 16, cfg, 7, "frozenhead")
    head0 = st.head.clone()
    assert abs(float(head0.std()) - 1 / 64) < 2e-3  # N(0, 1) / sqrt(F), F = 4096
    torch.testing.assert_close(st.fb, head0.T, rtol=0, atol=0)
    x = code_input(onoff(imgs[:64]), cfg.mode, cfg.steps)
    for _ in range(3):
        layer_step_obj(st, x, labels[:64], cfg, objective="frozenhead", eta_t=0.03)
    torch.testing.assert_close(st.head, head0, rtol=0, atol=0)
    torch.testing.assert_close(st.fb, head0.T, rtol=0, atol=0)
    assert not torch.allclose(st.w, w0)
    # pred / predsim initial state is the step-2B one
    ref = init_state(w0, 16, cfg, 7)
    got = init_state_obj(w0, 16, cfg, 7, "predsim")
    torch.testing.assert_close(got.fb, ref.fb, rtol=0, atol=0)


def test_predsim_with_beta_zero_is_pred():
    imgs, labels = _data(128)
    cfg = _cfg()
    w0 = normalize(torch.randn(256, 6 * 25), dim=1).view(256, 6, 5, 5)
    a = init_state_obj(w0, 16, cfg, 7, "pred")
    b = init_state_obj(w0, 16, cfg, 7, "predsim")
    x = code_input(onoff(imgs[:64]), cfg.mode, cfg.steps)
    for _ in range(3):
        layer_step_obj(a, x, labels[:64], cfg, objective="pred", eta_t=0.03)
        layer_step_obj(b, x, labels[:64], cfg, objective="predsim", eta_t=0.03, beta=0.0)
    torch.testing.assert_close(a.w, b.w, rtol=0, atol=0)
    c = init_state_obj(w0, 16, cfg, 7, "predsim")
    layer_step_obj(c, x, labels[:64], cfg, objective="predsim", eta_t=0.03)
    assert not torch.allclose(c.w, init_state_obj(w0, 16, cfg, 7, "pred").w)


def test_greedy_pred_is_bit_identical_to_step2b_greedy():
    imgs, labels = _data()
    cfg = _cfg()
    ref, _, _ = train_greedy_cosine(imgs, labels, cfg, arm="kp", depth=2, seed=0)
    got, _, _ = train_greedy_obj(imgs, labels, cfg, objective="pred", depth=2, seed=0)
    for a, b in zip(ref, got, strict=True):
        torch.testing.assert_close(a.w, b.w, rtol=0, atol=0)
        torch.testing.assert_close(a.var, b.var, rtol=0, atol=0)


def test_joint_without_ema_is_bit_identical_to_step2b_joint():
    imgs, labels = _data()
    cfg = _cfg()
    ref, _, _ = train_joint(imgs, labels, cfg, arm="kp", depth=3, seed=0)
    got, _, _ = train_joint_ema(imgs, labels, cfg, objective="pred", depth=3, seed=0)
    for a, b in zip(ref, got, strict=True):
        torch.testing.assert_close(a.w, b.w, rtol=0, atol=0)


def test_ema_keeps_layer1_and_changes_upper_layers():
    imgs, labels = _data()
    cfg = _cfg()
    ref, _, _ = train_joint_ema(imgs, labels, cfg, objective="pred", depth=3, seed=0)
    got, infos, _ = train_joint_ema(imgs, labels, cfg, objective="pred", depth=3, seed=0,
                                    tau=0.9)
    torch.testing.assert_close(ref[0].w, got[0].w, rtol=0, atol=0)
    assert not torch.allclose(ref[1].w, got[1].w)
    assert "ema_online_filter_cosine_mean" in infos[0] and infos[0][
        "ema_online_filter_cosine_mean"] > 0.5


def test_ema_tau_one_freezes_copy_after_first_step():
    imgs, labels = _data()
    cfg = _cfg(epochs=1)
    ck = []
    train_joint_ema(imgs, labels, cfg, objective="pred", depth=2, seed=0, tau=1.0,
                    on_epoch=ck.append)
    first = []
    cfg1 = StdConfig(**{**cfg.__dict__})
    # one-step reference: the copy equals layer 1 after its first step
    init_w = [v.w for v in sampled_stack(imgs, cfg1, 2, 0)]
    states = [init_state_obj(w, 32 // 2 ** (i + 1), cfg1, i, "pred")
              for i, w in enumerate(init_w)]
    emas = [None]
    ids = next(iter(epoch_batches(len(imgs), cfg1.batch, 0, 0)))
    joint_ema_step(states, emas, onoff(imgs[ids]), labels[ids], cfg1, objective="pred",
                   tau=1.0, eta_t=0.03)
    first.append(emas[0]["w"])
    torch.testing.assert_close(ck[-1]["emas"][0]["w"], first[0], rtol=0, atol=0)


def test_resume_is_exact():
    imgs, labels = _data()
    cfg = _cfg(epochs=2)
    full, _, _ = train_joint_ema(imgs, labels, cfg, objective="predsim", depth=2, seed=0,
                                 tau=0.99)
    ck = []
    train_joint_ema(imgs, labels, cfg, objective="predsim", depth=2, seed=0, tau=0.99,
                    on_epoch=ck.append)
    res, _, _ = train_joint_ema(imgs, labels, cfg, objective="predsim", depth=2, seed=0,
                                tau=0.99, resume=ck[0])
    for a, b in zip(full, res, strict=True):
        torch.testing.assert_close(a.w, b.w, rtol=0, atol=0)
    gfull, _, _ = train_greedy_obj(imgs, labels, cfg, objective="frozenhead", depth=2, seed=0)
    gck = []
    train_greedy_obj(imgs, labels, cfg, objective="frozenhead", depth=2, seed=0,
                     on_epoch=gck.append)
    mid = next(c for c in gck if c["layer"] == 1 and c["state"] is not None)
    gres, _, _ = train_greedy_obj(imgs, labels, cfg, objective="frozenhead", depth=2, seed=0,
                                  resume=mid)
    for a, b in zip(gfull, gres, strict=True):
        torch.testing.assert_close(a.w, b.w, rtol=0, atol=0)
