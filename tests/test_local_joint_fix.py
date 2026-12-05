import torch
from torch.nn.functional import cross_entropy

from snn.local_joint import train_joint
from snn.local_joint_fix import (
    Head2,
    active_layers,
    eta_mults,
    filter_live,
    head2_signals,
    init_head2,
    train_greedy_head2,
    train_joint_fix,
)
from snn.local_std import StdConfig


def _data(n=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.randint(0, 256, (n, 3, 32, 32), generator=g, dtype=torch.uint8)
    labels = torch.randint(10, (n,), generator=g)
    for c in range(10):
        imgs[labels == c, c % 3, : 8 + c, :] = 255
    return imgs, labels


def _cfg(epochs=3):
    return StdConfig(mode="if", epochs=epochs, batch=64, eta=0.03, calib_images=200)


def test_variant_none_is_bit_identical_to_step2b_joint():
    imgs, labels = _data()
    cfg = _cfg(epochs=2)
    for arm in ("kp", "dfa"):
        ref, _, _ = train_joint(imgs, labels, cfg, arm=arm, depth=2, seed=0)
        got, _, _ = train_joint_fix(imgs, labels, cfg, arm=arm, depth=2, seed=0)
        for a, b in zip(ref, got, strict=True):
            torch.testing.assert_close(a.w, b.w, rtol=0, atol=0)
            torch.testing.assert_close(a.var, b.var, rtol=0, atol=0)


def test_schedule_helpers():
    assert eta_mults("lowlr", 4) == [0.5, 1.0, 1.0, 1.0]
    assert eta_mults("stagger", 4) == [1.0] * 4
    assert [filter_live("stagger", layer, 3) for layer in range(4)] == [True, True, False, False]
    assert all(filter_live("none", layer, 0) for layer in range(4))
    assert active_layers("reinit", 1, 4) == 1 and active_layers("reinit", 2, 4) == 4
    assert active_layers("stagger", 0, 4) == 4


def test_stagger_freezes_upper_filters_until_start():
    imgs, labels = _data()
    cfg = _cfg(epochs=3)
    ck = []
    train_joint_fix(imgs, labels, cfg, arm="kp", depth=2, seed=0, variant="stagger",
                    on_epoch=ck.append)
    w_init = ck[0]["init"][1]
    # layer 2 starts at epoch 2: unchanged after epochs 1-2, changed after epoch 3
    torch.testing.assert_close(ck[1]["states"][1]["w"], w_init.cpu(), rtol=0, atol=1e-6)
    assert not torch.allclose(ck[2]["states"][1]["w"], w_init.cpu(), atol=1e-4)
    # but its head learned during the warm-up
    assert ck[1]["states"][1]["head"].abs().sum() > 0
    # layer 1 is identical to the plain joint regime (its update ignores layers above)
    ref = []
    train_joint_fix(imgs, labels, cfg, arm="kp", depth=2, seed=0, on_epoch=ref.append)
    torch.testing.assert_close(ck[2]["states"][0]["w"], ref[2]["states"][0]["w"], rtol=0, atol=0)


def test_lowlr_moves_layer1_less():
    imgs, labels = _data()
    cfg = _cfg(epochs=1)
    base, low = [], []
    train_joint_fix(imgs, labels, cfg, arm="kp", depth=2, seed=0, on_epoch=base.append)
    train_joint_fix(imgs, labels, cfg, arm="kp", depth=2, seed=0, variant="lowlr",
                    on_epoch=low.append)
    w0 = base[0]["init"][0].cpu()
    d_base = (base[0]["states"][0]["w"] - w0).norm()
    d_low = (low[0]["states"][0]["w"] - w0).norm()
    assert d_low < 0.75 * d_base


def test_reinit_resamples_upper_layers_and_resumes():
    imgs, labels = _data()
    cfg = _cfg(epochs=3)
    ck = []
    layers, infos, _ = train_joint_fix(imgs, labels, cfg, arm="kp", depth=2, seed=0,
                                       variant="reinit", on_epoch=ck.append)
    # epochs 0-1: layer 2 untouched (no steps); after epoch 2 it was re-initialised
    assert ck[1]["states"][1]["step"] == 0 and not ck[1]["reinit_done"]
    assert ck[2]["reinit_done"] and ck[2]["states"][1]["step"] == 4
    assert not torch.allclose(ck[2]["init"][1], ck[0]["init"][1])
    assert infos[0]["steps"] == 12 and infos[1]["steps"] == 4
    # resume from epoch 2 reproduces the final weights
    again, _, _ = train_joint_fix(imgs, labels, cfg, arm="kp", depth=2, seed=0,
                                  variant="reinit", resume=ck[1])
    for a, b in zip(layers, again, strict=True):
        torch.testing.assert_close(a.w, b.w)


def test_head2_signals_equal_autograd_with_transport_feedback():
    torch.manual_seed(0)
    dim, n = 40, 16
    cfg = StdConfig(b_init=0.01)
    hd = init_head2(dim, cfg, 3, hidden=24)
    hd.w2 = torch.randn(24, 10)
    hd = Head2(hd.w1.double(), hd.w1.T.double().clone(), hd.w2.double(),
               hd.w2.T.double().clone())
    fs = torch.randn(n, dim, dtype=torch.float64, requires_grad=True)
    t = torch.randint(10, (n,))
    loss = cross_entropy((fs @ hd.w1).clamp_min(0) @ hd.w2, t, reduction="sum")
    (g,) = torch.autograd.grad(loss, fs)
    with torch.no_grad():
        _, _, _, _, d_f = head2_signals(fs.detach(), t, hd)
    torch.testing.assert_close(d_f, g)


def test_head2_joint_and_greedy_run_resume_no_autograd():
    imgs, labels = _data()
    cfg = _cfg(epochs=2)
    ck = []
    layers, infos, _ = train_joint_fix(imgs, labels, cfg, arm="kp", depth=2, seed=0,
                                       head2=True, on_epoch=ck.append)
    assert "head2_b1_w1_cosine" in infos[1]
    assert ck[-1]["heads"][0]["w2"].abs().sum() > 0
    again, _, _ = train_joint_fix(imgs, labels, cfg, arm="kp", depth=2, seed=0, head2=True,
                                  resume=ck[0])
    for a, b in zip(layers, again, strict=True):
        torch.testing.assert_close(a.w, b.w)
        assert not a.w.requires_grad
    # DFA keeps both feedback matrices fixed
    dck = []
    train_joint_fix(imgs, labels, cfg, arm="dfa", depth=2, seed=0, head2=True,
                    on_epoch=dck.append)
    h0 = init_head2(ck[0]["states"][0]["head"].shape[0], cfg, 5000)
    torch.testing.assert_close(dck[-1]["heads"][0]["b1"], h0.b1)
    gck = []
    g1, ginfo, _ = train_greedy_head2(imgs, labels, cfg, arm="kp", depth=2, seed=0,
                                      on_epoch=gck.append)
    mid = next(c for c in gck if c["layer"] == 1 and c["state"] is not None)
    g2, _, _ = train_greedy_head2(imgs, labels, cfg, arm="kp", depth=2, seed=0, resume=mid)
    for a, b in zip(g1, g2, strict=True):
        torch.testing.assert_close(a.w, b.w)
    assert [i["layer"] for i in ginfo] == [1, 2]
