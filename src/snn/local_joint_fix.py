"""Step 2C: fixes for the joint local KP arm's upper-layer underfitting (CIFAR-10).

See ``docs/experiments/team_cifar_joint_fix_protocol.md``.  Builds on ``snn.local_joint``
(step 2B) without changing it.  Everything runs under ``torch.no_grad``; no layer ever
receives a gradient from another layer.

Joint-schedule variants (``variant``):

* ``none``    the step-2B joint regime (bit-identical to ``local_joint.train_joint``);
* ``lowlr``   per-layer eta multiplier (0.5, 1, 1, 1): layer 1 learns at half speed;
* ``stagger`` layer l (1-based) updates its filters only from epoch 2 (l - 1) on; before
              that its filter step is zero, while its local head, feedback matrix and
              normalisation / feature statistics keep updating (head warm-up);
* ``reinit``  epochs 0-1: layer 1 alone; at the start of epoch 2 layers 2-4 are
              re-initialised by the step-2A sampler from the *current* layer 1 (exactly
              calibrated), with fresh heads and feedback, then all layers train jointly.

The eta schedule is the step-2B global cosine over all 20 epochs (``eta_t`` depends on the
global minibatch counter), multiplied by the per-layer multiplier.

Two-layer local head (``head2=True``): the layer's standardised readout features ``fs``
(dim F) -> ``h = relu(fs W1)`` (hidden 512) -> logits ``h W2``.  Both head layers use the
step-2B normalised delta update (lr 32, eps 1, wd 2e-3).  W2 learns from ``e``; W1 learns
from ``d_h = (e B2) * [fs W1 > 0]``; the conv layer receives ``d_f = (d_h B1) / sd_f``.
KP: ``B2`` and ``B1`` receive the transposed updates of ``W2`` and ``W1`` (with the same
decay); DFA: both fixed.  The conv-layer rule downstream of ``d_f`` is unchanged.
"""

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import conv2d, cosine_similarity, normalize, one_hot

from snn.cifar import onoff
from snn.cifar_ladder import readout_pool
from snn.local_joint import (
    LayerState,
    calibrate_stack,
    cosine_eta,
    epoch_batches,
    init_state,
    layer_step,
    sampled_stack,
)
from snn.local_ladder import grid_unpool
from snn.local_std import (
    StdConfig,
    StdLayer,
    block_forward,
    calibrate,
    code_input,
    layer_input,
    local_weight_grad,
    sampled_dictionary,
)

VARIANTS = ("none", "lowlr", "stagger", "reinit")
HIDDEN = 512
LOWLR = (0.5, 1.0, 1.0, 1.0)
STAGGER_EPOCHS = 2  # layer l starts at epoch STAGGER_EPOCHS * (l - 1)
REINIT_EPOCHS = 2  # layer 1 alone for this many epochs


@dataclass
class Head2:
    w1: Tensor  # [F, H]
    b1: Tensor  # [H, F]  feedback of W1 (KP mirror of W1^T)
    w2: Tensor  # [H, 10]
    b2: Tensor  # [10, H]  feedback of W2

    def to_dict(self) -> dict:
        return {k: getattr(self, k).detach().cpu().clone() for k in ("w1", "b1", "w2", "b2")}

    @classmethod
    def from_dict(cls, d: dict, dev) -> "Head2":
        return cls(*(d[k].to(dev) for k in ("w1", "b1", "w2", "b2")))


def init_head2(dim: int, cfg: StdConfig, seed: int, hidden: int = HIDDEN) -> Head2:
    gen = torch.Generator().manual_seed(seed)
    w1 = torch.randn(dim, hidden, generator=gen) / math.sqrt(dim)
    b1 = torch.randn(hidden, dim, generator=gen) * cfg.b_init
    b2 = torch.randn(10, hidden, generator=gen) * cfg.b_init
    dev = cfg.device
    return Head2(w1.to(dev), b1.to(dev), torch.zeros(hidden, 10, device=dev), b2.to(dev))


@torch.no_grad()
def head2_signals(fs: Tensor, t: Tensor, hd: Head2):
    """Forward of the 2-layer head and its local error signals: returns
    (prob, e, h, d_h, d_f) with ``d_h = (e B2) * relu'(a1)`` and ``d_f = d_h B1``."""
    a1 = fs @ hd.w1
    h = a1.clamp_min(0)
    prob = (h @ hd.w2).softmax(1)
    e = prob - one_hot(t, 10).float()
    d_h = (e @ hd.b2) * (a1 > 0).to(a1.dtype)
    return prob, e, h, d_h, d_h @ hd.b1


@torch.no_grad()
def layer_step_head2(st: LayerState, hd: Head2, x: Tensor, t: Tensor, cfg: StdConfig, *,
                     arm: str, eta_t: float, track: bool = False) -> Tensor:
    """``local_joint.layer_step`` with the two-layer local head (``st.head`` / ``st.fb``
    are unused).  Returns the layer's pre-update pooled output."""
    w = st.w
    c = conv2d(x, w, padding=w.shape[-1] // 2)
    bm, bv = c.mean((0, 2, 3)), c.var((0, 2, 3), unbiased=False)
    if st.step == 0:
        st.bn_mean, st.bn_var = bm, bv
    else:
        st.bn_mean = cfg.bn_momentum * st.bn_mean + (1 - cfg.bn_momentum) * bm
        st.bn_var = cfg.bn_momentum * st.bn_var + (1 - cfg.bn_momentum) * bv
    y, z, idx = block_forward(x, w, st.bn_mean, st.bn_var, cfg.mode, cfg.steps, cfg.theta)
    f = readout_pool(y)
    st.stats.update(f)
    fs = (f - st.stats.mean) / st.stats.sd
    prob, e, h, d_h, d_f = head2_signals(fs, t, hd)
    if track:
        st.correct += float((prob.argmax(1) == t).sum())
        st.seen += len(t)
    step_h = h / (cfg.head_eps + (h * h).sum(1, keepdim=True))
    d_w2 = -cfg.head_lr * step_h.T @ e / len(t)
    step_f = fs / (cfg.head_eps + (fs * fs).sum(1, keepdim=True))
    d_w1 = -cfg.head_lr * step_f.T @ d_h / len(t)
    hd.w2.mul_(1 - cfg.wd).add_(d_w2)
    hd.w1.mul_(1 - cfg.wd).add_(d_w1)
    if arm == "kp":
        hd.b2.mul_(1 - cfg.wd).add_(d_w2.T)
        hd.b1.mul_(1 - cfg.wd).add_(d_w1.T)
    elif arm != "dfa":
        raise ValueError(arm)
    kch = w.shape[0]
    d_y = grid_unpool(d_f / st.stats.sd, y.shape[-1], kch)
    grad = local_weight_grad(x, w, z, idx, d_y, st.bn_var, cfg.mode, cfg.theta) / len(t)
    st.rms.mul_(cfg.rms_momentum).add_((1 - cfg.rms_momentum) * grad.flatten(1).pow(2).sum(1))
    denom = (st.rms / (1 - cfg.rms_momentum ** (st.step + 1))).sqrt() + 1e-12
    w = w - eta_t * grad / denom[:, None, None, None]
    st.w = normalize(w.flatten(1), dim=1).view_as(w)
    st.step += 1
    return y


def head2_info(hd: Head2) -> dict:
    return {"head2_b2_w2_cosine": float(cosine_similarity(hd.b2.flatten(), hd.w2.T.flatten(),
                                                          dim=0)),
            "head2_b1_w1_cosine": float(cosine_similarity(hd.b1.flatten(), hd.w1.T.flatten(),
                                                          dim=0))}


def eta_mults(variant: str, depth: int) -> list[float]:
    return list(LOWLR[:depth]) if variant == "lowlr" else [1.0] * depth


def active_layers(variant: str, epoch: int, depth: int) -> int:
    """Number of bottom layers that run a forward / update step in this epoch."""
    if variant == "reinit" and epoch < REINIT_EPOCHS:
        return 1
    return depth


def filter_live(variant: str, layer: int, epoch: int) -> bool:
    """Whether layer ``layer`` (0-based) takes a non-zero filter step in ``epoch``."""
    return variant != "stagger" or epoch >= STAGGER_EPOCHS * layer


def _step(st, hd, x, t, cfg, arm, eta_t, track):
    if hd is None:
        return layer_step(st, x, t, cfg, arm=arm, eta_t=eta_t, track=track)
    return layer_step_head2(st, hd, x, t, cfg, arm=arm, eta_t=eta_t, track=track)


def _head2_dim(st: LayerState) -> int:
    return st.head.shape[0]


@torch.no_grad()
def resample_upper(images: Tensor, w1: Tensor, cfg: StdConfig, depth: int, seed: int):
    """Step-2A sampler for layers 2..depth on top of the current (exactly calibrated)
    layer 1.  Returns the new initial filters of layers 2..depth."""
    mean, var = calibrate(images, [], w1.to(cfg.device), cfg, cfg.calib_images, seed * 10)
    layers = [StdLayer(w1.cpu(), mean.cpu(), var.cpu())]
    for layer in range(1, depth):
        w0 = sampled_dictionary(images, layers, layer, cfg, seed)
        m, v = calibrate(images, [x.to(cfg.device) for x in layers], w0.to(cfg.device), cfg,
                         cfg.calib_images, seed * 10 + layer)
        layers.append(StdLayer(w0, m.cpu(), v.cpu()))
    return [x.w for x in layers[1:]]


@torch.no_grad()
def train_joint_fix(images, labels, cfg: StdConfig, *, arm: str, depth: int, seed: int,
                    variant: str = "none", head2: bool = False, resume: dict | None = None,
                    on_epoch=None):
    """Joint local training with a schedule ``variant`` and optionally the 2-layer head.
    Checkpoint: ``{"epoch", "states", "heads", "init", "reinit_done"}``."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    dev = cfg.device
    sides = [images.shape[-1] // 2 ** (i + 1) for i in range(depth)]
    if resume is None:
        init_w = [v.w for v in sampled_stack(images, cfg, depth, seed)]
        states = [init_state(w, sides[i], cfg, seed * 10 + i) for i, w in enumerate(init_w)]
        heads = ([init_head2(_head2_dim(s), cfg, seed * 10 + i + 5000)
                  for i, s in enumerate(states)] if head2 else [None] * depth)
        start, reinit_done = 0, False
    else:
        init_w = resume["init"]
        states = [LayerState.from_dict(d, cfg) for d in resume["states"]]
        heads = ([Head2.from_dict(d, dev) for d in resume["heads"]] if head2
                 else [None] * depth)
        start, reinit_done = resume["epoch"], resume.get("reinit_done", False)
    mults = eta_mults(variant, depth)
    per_epoch = math.ceil(len(images) / cfg.batch)
    n_steps = cfg.epochs * per_epoch
    t0 = time.time()
    for epoch in range(start, cfg.epochs):
        if variant == "reinit" and epoch >= REINIT_EPOCHS and not reinit_done:
            new_w = resample_upper(images, states[0].w, cfg, depth, seed)
            for i, w in enumerate(new_w, start=1):
                init_w[i] = w
                states[i] = init_state(w, sides[i], cfg, seed * 10 + i)
                if head2:
                    heads[i] = init_head2(_head2_dim(states[i]), cfg, seed * 10 + i + 5000)
            reinit_done = True
        last = epoch == cfg.epochs - 1
        n_act = active_layers(variant, epoch, depth)
        te = time.time()
        for k, ids in enumerate(epoch_batches(len(images), cfg.batch, seed, epoch)):
            p = onoff(images[ids].to(dev))
            t = labels[ids].to(dev)
            eta_g = cosine_eta(cfg.eta, epoch * per_epoch + k, n_steps)
            x = code_input(p, cfg.mode, cfg.steps)
            for i in range(n_act):
                eta_i = eta_g * mults[i] if filter_live(variant, i, epoch) else 0.0
                x = _step(states[i], heads[i], x, t, cfg, arm, eta_i, last)
        if on_epoch is not None:
            on_epoch({"epoch": epoch + 1, "states": [s.to_dict() for s in states],
                      "heads": [h.to_dict() for h in heads] if head2 else None,
                      "init": list(init_w), "reinit_done": reinit_done,
                      "epoch_seconds": time.time() - te})
    infos = []
    for i, s in enumerate(states):
        info = {"arm": arm, "variant": variant, "head2": head2, "layer": i + 1, **s.info()}
        if head2:
            info.update(head2_info(heads[i]))
            info.pop("feedback_head_cosine")
        infos.append(info)
    layers = calibrate_stack(images, [s.w for s in states], cfg, seed)
    return layers, infos, time.time() - t0


@torch.no_grad()
def train_greedy_head2(images, labels, cfg: StdConfig, *, arm: str, depth: int, seed: int,
                       resume: dict | None = None, on_epoch=None):
    """``local_joint.train_greedy_cosine`` with the two-layer local head (same batch order,
    init and eta schedule).  Resume format as there, plus ``"head"``."""
    dev = cfg.device
    done: list[StdLayer] = []
    infos: list[dict] = []
    cur = None
    if resume is not None:
        for d in resume["done"]:
            done.append(StdLayer(d["w"], d["mean"], d["var"]))
            infos.append(d["info"])
        cur = resume
    per_epoch = math.ceil(len(images) / cfg.batch)
    n_steps = cfg.epochs * per_epoch
    t0 = time.time()
    for layer in range(len(done), depth):
        lower = [v.to(dev) for v in done]
        if cur is not None and cur.get("state") is not None and cur["layer"] == layer:
            st, start = LayerState.from_dict(cur["state"], cfg), cur["epoch"]
            hd = Head2.from_dict(cur["head"], dev)
        else:
            w0 = sampled_dictionary(images, done, layer, cfg, seed)
            st, start = init_state(w0, images.shape[-1] // 2 ** (layer + 1), cfg,
                                   seed * 10 + layer), 0
            hd = init_head2(_head2_dim(st), cfg, seed * 10 + layer + 5000)
        cur = None
        for epoch in range(start, cfg.epochs):
            last = epoch == cfg.epochs - 1
            te = time.time()
            for ids in epoch_batches(len(images), cfg.batch, seed * 10 + layer, epoch):
                x = layer_input(images[ids], lower, cfg)
                layer_step_head2(st, hd, x, labels[ids].to(dev), cfg, arm=arm,
                                 eta_t=cosine_eta(cfg.eta, st.step, n_steps), track=last)
            if on_epoch is not None and epoch + 1 < cfg.epochs:
                on_epoch({"done": [{**v.state(), "info": i}
                                   for v, i in zip(done, infos, strict=True)],
                          "layer": layer, "epoch": epoch + 1, "state": st.to_dict(),
                          "head": hd.to_dict(), "epoch_seconds": time.time() - te})
        mean, var = calibrate(images, lower, st.w, cfg, cfg.calib_images, seed * 10 + layer)
        done.append(StdLayer(st.w.cpu(), mean.cpu(), var.cpu()))
        info = {"arm": arm, "variant": "greedy", "head2": True, "layer": layer + 1, **st.info(),
                **head2_info(hd)}
        info.pop("feedback_head_cosine")
        infos.append(info)
        if on_epoch is not None:
            on_epoch({"done": [{**v.state(), "info": i} for v, i in zip(done, infos, strict=True)],
                      "layer": layer + 1, "epoch": 0, "state": None, "head": None,
                      "epoch_seconds": time.time() - te})
    return done, infos, time.time() - t0
