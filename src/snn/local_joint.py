"""Joint (simultaneous) and greedy-cosine layer-local training of the standard layer.

See ``docs/experiments/team_cifar_joint_local.md`` (step 2B).  Reuses the step-2A layer
and rule from ``snn.local_std`` unchanged; only the training *regime* differs:

* ``layer_step``: one minibatch update of one layer from its own local head (the body of
  ``local_std.train_layer_std``, factored out).  Everything runs under ``torch.no_grad``;
  the error reaches W only through the layer's own B (no cross-layer gradient).
* ``train_joint``: every minibatch passes through all layers; each layer computes its
  forward with its current (pre-update) weights, updates itself from its own head, and
  hands its detached pre-update output to the layer above.  Cosine-decayed eta.
* ``train_greedy_cosine``: the step-2A greedy recipe (lower layers trained, calibrated and
  frozen) with a cosine-decayed eta and any number of epochs per layer.

Arms: ``kp`` (Kolen-Pollack: B receives the head's delta update) or ``dfa`` (B fixed at
its initial random draw, the same draw as KP).
"""

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import conv2d, cosine_similarity, normalize, one_hot

from snn.cifar import onoff
from snn.cifar_ladder import grid_of, readout_pool
from snn.local_ladder import RunningStats, grid_unpool
from snn.local_std import (
    LayerInputCache,
    StdConfig,
    StdLayer,
    block_forward,
    calibrate,
    code_input,
    local_weight_grad,
    sampled_dictionary,
)


@dataclass
class LayerState:
    w: Tensor
    w0: Tensor
    head: Tensor
    fb: Tensor
    stats: RunningStats
    bn_mean: Tensor
    bn_var: Tensor
    rms: Tensor
    step: int = 0
    correct: float = 0.0
    seen: int = 0

    def to_dict(self) -> dict:
        def c(v: Tensor) -> Tensor:  # a copy: the live tensors are updated in place
            return v.detach().cpu().clone()

        return {"w": c(self.w), "w0": c(self.w0), "head": c(self.head), "fb": c(self.fb),
                "f_mean": c(self.stats.mean), "f_var": c(self.stats.var),
                "f_started": self.stats.started, "bn_mean": c(self.bn_mean),
                "bn_var": c(self.bn_var), "rms": c(self.rms), "step": self.step,
                "correct": self.correct, "seen": self.seen}

    @classmethod
    def from_dict(cls, d: dict, cfg: StdConfig) -> "LayerState":
        dev = cfg.device
        stats = RunningStats(d["head"].shape[0], cfg.stat_momentum, dev)
        stats.mean, stats.var = d["f_mean"].to(dev), d["f_var"].to(dev)
        stats.started = d["f_started"]
        return cls(d["w"].to(dev), d["w0"].to(dev), d["head"].to(dev), d["fb"].to(dev), stats,
                   d["bn_mean"].to(dev), d["bn_var"].to(dev), d["rms"].to(dev), d["step"],
                   d["correct"], d["seen"])

    def info(self) -> dict:
        return {"steps": self.step,
                "head_train_acc_last_epoch": self.correct / max(self.seen, 1),
                "feedback_head_cosine": float(cosine_similarity(
                    self.fb.flatten(), self.head.T.flatten(), dim=0)),
                "filter_cosine_to_init_mean": float(
                    (self.w.flatten(1) * self.w0.flatten(1)).sum(1).mean())}


def init_state(w0: Tensor, side_out: int, cfg: StdConfig, fb_seed: int) -> LayerState:
    """``side_out``: spatial side of the layer's pooled output.  B is drawn from
    ``Generator(fb_seed)`` first, exactly as ``train_layer_std`` does."""
    dev = cfg.device
    gen = torch.Generator().manual_seed(fb_seed)
    kch = w0.shape[0]
    dim = kch * grid_of(side_out) ** 2
    fb = (torch.randn(10, dim, generator=gen) * cfg.b_init).to(dev)
    return LayerState(w=w0.clone().to(dev), w0=w0.clone().to(dev),
                      head=torch.zeros(dim, 10, device=dev), fb=fb,
                      stats=RunningStats(dim, cfg.stat_momentum, dev),
                      bn_mean=torch.zeros(kch, device=dev), bn_var=torch.ones(kch, device=dev),
                      rms=torch.zeros(kch, device=dev))


def cosine_eta(eta: float, step: int, n_steps: int) -> float:
    return eta * 0.5 * (1 + math.cos(math.pi * step / n_steps))


@torch.no_grad()
def layer_step(st: LayerState, x: Tensor, t: Tensor, cfg: StdConfig, *, arm: str,
               eta_t: float, track: bool = False) -> Tensor:
    """One local update of one layer (in place on ``st``).  Returns the layer's pre-update
    pooled output (detached), i.e. the input the layer above sees on this minibatch."""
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
    prob = (fs @ st.head).softmax(1)
    e = prob - one_hot(t, 10).float()
    if track:
        st.correct += float((prob.argmax(1) == t).sum())
        st.seen += len(t)
    lr_step = fs / (cfg.head_eps + (fs * fs).sum(1, keepdim=True))
    d_head = -cfg.head_lr * lr_step.T @ e / len(t)
    st.head.mul_(1 - cfg.wd).add_(d_head)
    if arm == "kp":
        st.fb.mul_(1 - cfg.wd).add_(d_head.T)
    elif arm != "dfa":
        raise ValueError(arm)
    kch = w.shape[0]
    d_y = grid_unpool((e @ st.fb) / st.stats.sd, y.shape[-1], kch)
    grad = local_weight_grad(x, w, z, idx, d_y, st.bn_var, cfg.mode, cfg.theta) / len(t)
    st.rms.mul_(cfg.rms_momentum).add_((1 - cfg.rms_momentum) * grad.flatten(1).pow(2).sum(1))
    denom = (st.rms / (1 - cfg.rms_momentum ** (st.step + 1))).sqrt() + 1e-12
    w = w - eta_t * grad / denom[:, None, None, None]
    st.w = normalize(w.flatten(1), dim=1).view_as(w)
    st.step += 1
    return y


def epoch_batches(n: int, batch: int, seed: int, epoch: int):
    gen = torch.Generator().manual_seed(seed * 1000 + epoch)
    return torch.randperm(n, generator=gen).split(batch)


@torch.no_grad()
def joint_step(states: list[LayerState], p: Tensor, t: Tensor, cfg: StdConfig, *, arm: str,
               eta_t: float, track: bool = False) -> None:
    """One joint minibatch: ON/OFF probabilities ``p`` -> every layer updates once."""
    x = code_input(p, cfg.mode, cfg.steps)
    for st in states:
        x = layer_step(st, x, t, cfg, arm=arm, eta_t=eta_t, track=track)


@torch.no_grad()
def sampled_stack(images: Tensor, cfg: StdConfig, depth: int, seed: int) -> list[StdLayer]:
    """The step-2A ``sampled_std`` stack (sampled init + exact calibration per layer)."""
    layers: list[StdLayer] = []
    for layer in range(depth):
        w0 = sampled_dictionary(images, layers, layer, cfg, seed)
        mean, var = calibrate(images, [v.to(cfg.device) for v in layers], w0.to(cfg.device),
                              cfg, cfg.calib_images, seed * 10 + layer)
        layers.append(StdLayer(w0, mean.cpu(), var.cpu()))
    return layers


@torch.no_grad()
def calibrate_stack(images: Tensor, ws: list[Tensor], cfg: StdConfig, seed: int) -> list[StdLayer]:
    layers: list[StdLayer] = []
    for layer, w in enumerate(ws):
        mean, var = calibrate(images, [v.to(cfg.device) for v in layers], w.to(cfg.device), cfg,
                              cfg.calib_images, seed * 10 + layer)
        layers.append(StdLayer(w.cpu(), mean.cpu(), var.cpu()))
    return layers


@torch.no_grad()
def train_joint(images, labels, cfg: StdConfig, *, arm: str, depth: int, seed: int,
                resume: dict | None = None, on_epoch=None):
    """Joint local training from the sampled stack.  ``resume``: a checkpoint written by
    ``on_epoch(ckpt)`` (``{"epoch": e, "states": [...], "init": [...]}``)."""
    dev = cfg.device
    if resume is None:
        init = sampled_stack(images, cfg, depth, seed)
        init_w = [v.w for v in init]
        states = [init_state(w, images.shape[-1] // 2 ** (i + 1), cfg, seed * 10 + i)
                  for i, w in enumerate(init_w)]
        start = 0
    else:
        init_w = resume["init"]
        states = [LayerState.from_dict(d, cfg) for d in resume["states"]]
        start = resume["epoch"]
    per_epoch = math.ceil(len(images) / cfg.batch)
    n_steps = cfg.epochs * per_epoch
    t0 = time.time()
    for epoch in range(start, cfg.epochs):
        last = epoch == cfg.epochs - 1
        te = time.time()
        for ids in epoch_batches(len(images), cfg.batch, seed, epoch):
            p = onoff(images[ids].to(dev))
            t = labels[ids].to(dev)
            eta_t = cosine_eta(cfg.eta, states[0].step, n_steps)
            joint_step(states, p, t, cfg, arm=arm, eta_t=eta_t, track=last)
        if on_epoch is not None:
            on_epoch({"epoch": epoch + 1, "states": [s.to_dict() for s in states], "init": init_w,
                      "epoch_seconds": time.time() - te})
    infos = [{"arm": arm, "layer": i + 1, **s.info()} for i, s in enumerate(states)]
    layers = calibrate_stack(images, [s.w for s in states], cfg, seed)
    return layers, infos, time.time() - t0


@torch.no_grad()
def train_greedy_cosine(images, labels, cfg: StdConfig, *, arm: str, depth: int, seed: int,
                        resume: dict | None = None, on_epoch=None):
    """Step-2A greedy recipe with a cosine eta per layer.  ``resume``:
    ``{"done": [StdLayer state dicts + info], "layer": l, "epoch": e, "state": {...}}``."""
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
        else:
            w0 = sampled_dictionary(images, done, layer, cfg, seed)
            st, start = init_state(w0, images.shape[-1] // 2 ** (layer + 1), cfg,
                                   seed * 10 + layer), 0
        cur = None
        inputs = LayerInputCache(images, lower, cfg)
        for epoch in range(start, cfg.epochs):
            last = epoch == cfg.epochs - 1
            te = time.time()
            for ids in epoch_batches(len(images), cfg.batch, seed * 10 + layer, epoch):
                x = inputs(ids)
                layer_step(st, x, labels[ids].to(dev), cfg, arm=arm,
                           eta_t=cosine_eta(cfg.eta, st.step, n_steps), track=last)
            if on_epoch is not None and epoch + 1 < cfg.epochs:
                on_epoch({"done": [{**v.state(), "info": i}
                                   for v, i in zip(done, infos, strict=True)],
                          "layer": layer, "epoch": epoch + 1, "state": st.to_dict(),
                          "epoch_seconds": time.time() - te})
        mean, var = calibrate(images, lower, st.w, cfg, cfg.calib_images, seed * 10 + layer)
        done.append(StdLayer(st.w.cpu(), mean.cpu(), var.cpu()))
        infos.append({"arm": arm, "layer": layer + 1, **st.info()})
        if on_epoch is not None:
            on_epoch({"done": [{**v.state(), "info": i} for v, i in zip(done, infos, strict=True)],
                      "layer": layer + 1, "epoch": 0, "state": None,
                      "epoch_seconds": time.time() - te})
    return done, infos, time.time() - t0
