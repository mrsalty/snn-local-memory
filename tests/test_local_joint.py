import copy

import torch

from snn.cifar import onoff
from snn.local_joint import (
    LayerState,
    cosine_eta,
    init_state,
    joint_step,
    layer_step,
    sampled_stack,
    train_greedy_cosine,
    train_joint,
)
from snn.local_std import StdConfig, code_input, layer_input, train_layer_std


def _data(n=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.randint(0, 256, (n, 3, 32, 32), generator=g, dtype=torch.uint8)
    labels = torch.randint(10, (n,), generator=g)
    for c in range(10):
        imgs[labels == c, c % 3, : 8 + c, :] = 255
    return imgs, labels


def _states(imgs, cfg, depth=3, seed=0):
    init = sampled_stack(imgs, cfg, depth, seed)
    return [init_state(v.w, 32 // 2 ** (i + 1), cfg, seed * 10 + i) for i, v in enumerate(init)]


def _clone(states):
    return [LayerState.from_dict(copy.deepcopy(s.to_dict()), StdConfig()) for s in states]


def test_joint_step_equals_per_layer_updates_with_same_inputs():
    imgs, labels = _data()
    for mode in ("if", "analog"):
        cfg = StdConfig(mode=mode, calib_images=200)
        for arm in ("kp", "dfa"):
            states = _states(imgs, cfg)
            ref = _clone(states)
            p, t = onoff(imgs[:64]), labels[:64]
            # one joint step (two consecutive steps, to cover the EMA branch too)
            for _ in range(2):
                joint_step(states, p, t, cfg, arm=arm, eta_t=0.05)
                # reference: per-layer update, input = pre-update output of the layer below
                x = code_input(p, cfg.mode, cfg.steps)
                for st in ref:
                    x = layer_step(st, x, t, cfg, arm=arm, eta_t=0.05)
            for a, b in zip(states, ref, strict=True):
                for key in ("w", "head", "fb", "bn_mean", "bn_var", "rms"):
                    torch.testing.assert_close(getattr(a, key), getattr(b, key))
                assert a.step == b.step == 2
            # the update did change every layer
            for a, b in zip(states, _states(imgs, cfg), strict=True):
                assert not torch.allclose(a.w, b.w)


def test_joint_layer_update_ignores_layers_above():
    """Layer l's update depends only on its own input and head: removing the layers
    above leaves it unchanged (no cross-layer gradient)."""
    imgs, labels = _data()
    cfg = StdConfig(mode="if", calib_images=200)
    full = _states(imgs, cfg)
    short = _clone(full)[:2]
    p, t = onoff(imgs[:64]), labels[:64]
    joint_step(full, p, t, cfg, arm="kp", eta_t=0.1)
    joint_step(short, p, t, cfg, arm="kp", eta_t=0.1)
    for a, b in zip(full[:2], short, strict=True):
        torch.testing.assert_close(a.w, b.w)
        torch.testing.assert_close(a.fb, b.fb)


def test_layer_step_reproduces_one_step_of_step2a_rule():
    imgs, labels = _data(n=64)
    for mode in ("if", "analog"):
        cfg = StdConfig(mode=mode, epochs=1, batch=64, eta=0.07, calib_images=64)
        w0 = sampled_stack(imgs, cfg, 1, 0)[0].w
        w_ref, _ = train_layer_std(imgs, labels, [], w0, cfg, arm="kp_std", seed=5)
        st = init_state(w0, 16, cfg, 5)
        gen = torch.Generator().manual_seed(5)
        torch.randn(10, st.fb.shape[1], generator=gen)  # B draw, as train_layer_std
        ids = torch.randperm(64, generator=gen)
        layer_step(st, layer_input(imgs[ids], [], cfg), labels[ids], cfg, arm="kp", eta_t=cfg.eta)
        torch.testing.assert_close(st.w, w_ref, rtol=1e-5, atol=1e-6)


def test_no_autograd_anywhere():
    imgs, labels = _data()
    cfg = StdConfig(mode="if", calib_images=200)
    states = _states(imgs, cfg)
    joint_step(states, onoff(imgs[:32]), labels[:32], cfg, arm="kp", eta_t=0.1)
    for s in states:
        for key in ("w", "head", "fb"):
            assert not getattr(s, key).requires_grad


def test_cosine_schedule():
    assert cosine_eta(0.1, 0, 100) == 0.1
    assert abs(cosine_eta(0.1, 50, 100) - 0.05) < 1e-12
    assert cosine_eta(0.1, 100, 100) < 1e-12


def test_trainers_run_resume_and_dfa_keeps_b():
    imgs, labels = _data()
    cfg = StdConfig(mode="if", epochs=2, batch=64, eta=0.03, calib_images=200)
    ckpts = []
    layers, infos, _ = train_joint(imgs, labels, cfg, arm="kp", depth=2, seed=0,
                                   on_epoch=ckpts.append)
    assert len(layers) == 2 and len(ckpts) == 2
    assert infos[0]["steps"] == 2 * 4
    # resume from the epoch-1 checkpoint reproduces the final weights
    layers2, _, _ = train_joint(imgs, labels, cfg, arm="kp", depth=2, seed=0, resume=ckpts[0])
    for a, b in zip(layers, layers2, strict=True):
        torch.testing.assert_close(a.w, b.w)
        torch.testing.assert_close(a.mean, b.mean)
    # DFA: B unchanged, equal to KP's initial draw
    dck = []
    train_joint(imgs, labels, cfg, arm="dfa", depth=2, seed=0, on_epoch=dck.append)
    init = _states(imgs, cfg, depth=2)
    for d, s in zip(dck[-1]["states"], init, strict=True):
        torch.testing.assert_close(d["fb"], s.fb.cpu())
    # greedy cosine with resume
    gck = []
    g1, ginfo, _ = train_greedy_cosine(imgs, labels, cfg, arm="kp", depth=2, seed=0,
                                       on_epoch=gck.append)
    mid = next(c for c in gck if c["layer"] == 1 and c["state"] is not None)
    g2, _, _ = train_greedy_cosine(imgs, labels, cfg, arm="kp", depth=2, seed=0, resume=mid)
    for a, b in zip(g1, g2, strict=True):
        torch.testing.assert_close(a.w, b.w)
    assert [i["layer"] for i in ginfo] == [1, 2]
