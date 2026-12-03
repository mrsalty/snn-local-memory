"""Layer-local supervised conv ladder: Kolen-Pollack three-factor rule and controls.

Built on the team's shared code (``snn.cifar``, ``snn.cifar_ladder``, copied verbatim
from the reference engineer's worktree): same cosine top-k layers, same IF coding,
same sampled-patch initialisation (``learn_layer(rule="sampled")``), same readout
geometry and the same ``softmax_delta_readout``.  Only the learning rule is new.

Learning (greedy, bottom-up; lower layers frozen; per layer):

* a local linear head on the layer's own message ``m = avgpool2(code(u))`` pooled to
  ``min(4, side)`` (``readout_pool``), features standardised by running EMA statistics,
  trained by the normalised softmax delta rule; ``e = softmax(z) - onehot``.
* ``d = e B`` is sent back to the layer's cells (feedback matrix ``B``, 10 x F), spread
  uniformly over each readout-grid cell and 2x2 pooling window (fixed spatial wiring;
  the IF coder is treated as identity).
* three-factor update of filter i, summed over batch and locations:
  ``dW_i = -[gate_i (d_i - u_i <u, d>) / ||a||] * patch / ||patch||`` with ``gate`` the
  top-k membership, ``u``/``a`` the normalised / raw evidence (derivative of the
  per-location normalisation: a local population quantity) and ``patch/||patch||`` the
  presynaptic trace seen by the cosine.  Divided by the running RMS of that filter's
  update norm; linearly decaying step; filter renormalised.
* arms: ``kp`` (B receives exactly the head's delta update, transposed; head and B both
  weight-decayed -> B aligns without weight transport), ``dfa`` (B fixed random),
  ``kp_shuffled`` (kp on a fixed random permutation of the training labels),
  ``sampled`` (no learning), ``exact`` (autograd gradient of the same local head
  objective; the ceiling).
"""

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import (
    avg_pool2d,
    conv2d,
    cosine_similarity,
    cross_entropy,
    normalize,
    one_hot,
)
from torch.nn.grad import conv2d_weight

from snn.cifar import if_rate, onoff
from snn.cifar_ladder import grid_of, learn_layer, local_forward, readout_pool


@dataclass
class LocalConfig:
    k: int = 8
    mode: str = "analog"  # analog | if (training and encoding)
    steps: int = 4
    epochs: int = 2
    batch: int = 128
    eta: float = 0.01
    head_lr: float = 32.0
    head_eps: float = 1.0
    wd: float = 2e-3
    b_init: float = 0.01
    stat_momentum: float = 0.99
    rms_momentum: float = 0.99
    exact_lr: float = 1e-3
    device: str = "cpu"


def cosine_topk_parts(x: Tensor, w: Tensor, k: int):
    """Same computation as ``cifar_ladder.cos_topk`` (w already unit norm), also
    returning raw evidence, patch norm and top-k mask."""
    pad = w.shape[-1] // 2
    scores = conv2d(x, w, padding=pad)
    ones = torch.ones(1, x.shape[1], w.shape[-1], w.shape[-1], device=x.device, dtype=x.dtype)
    norm = conv2d(x * x, ones, padding=pad).clamp_min(0).add(1e-8).sqrt()
    cos = scores / norm
    vals, idx = cos.topk(k + 1, dim=1)
    ev = (vals[:, :k] - vals[:, k:]).clamp_min(0)
    act = torch.zeros_like(cos).scatter(1, idx[:, :k], ev)
    mask = torch.zeros_like(cos).scatter(1, idx[:, :k], 1.0)
    return normalize(act, dim=1, eps=1e-8), act, norm, mask


def code(a: Tensor, mode: str, steps: int) -> Tensor:
    return if_rate(a, steps)[0] if mode == "if" else a


@torch.no_grad()
def layer_input(images: Tensor, lower: list[Tensor], cfg: LocalConfig) -> Tensor:
    p = onoff(images.to(cfg.device))
    if not lower:
        return code(p, cfg.mode, cfg.steps)
    outs, _ = local_forward(p, lower, mode=cfg.mode, steps=cfg.steps)
    return outs[-1]


def grid_unpool(d: Tensor, side: int, channels: int) -> Tensor:
    """Adjoint of ``readout_pool`` for divisible sizes: spread each cell's value / area."""
    g = grid_of(side)
    if side % g:
        raise ValueError("non-divisible grid")
    r = side // g
    d = d.reshape(len(d), channels, g, g)
    return d.repeat_interleave(r, 2).repeat_interleave(r, 3) / (r * r)


class RunningStats:
    def __init__(self, dim, momentum, device):
        self.m = momentum
        self.mean = torch.zeros(dim, device=device)
        self.var = torch.ones(dim, device=device)
        self.started = False

    def update(self, f: Tensor):
        mu, var = f.mean(0), f.var(0, unbiased=False)
        if not self.started:
            self.mean, self.var, self.started = mu, var, True
        else:
            self.mean = self.m * self.mean + (1 - self.m) * mu
            self.var = self.m * self.var + (1 - self.m) * var

    @property
    def sd(self):
        sd = self.var.sqrt()
        return torch.where(sd > 1e-4, sd, torch.ones_like(sd))


def _batches(n, batch, epochs, gen):
    for _ in range(epochs):
        yield from torch.randperm(n, generator=gen).split(batch)


@torch.no_grad()
def train_layer_local(images, labels, lower, w0, cfg: LocalConfig, *, arm: str, seed: int):
    dev = cfg.device
    gen = torch.Generator().manual_seed(seed)
    w = w0.clone().to(dev)
    lower = [v.to(dev) for v in lower]
    kch = w.shape[0]
    side = images.shape[-1] // 2 ** (len(lower) + 1)
    dim = kch * grid_of(side) ** 2
    head = torch.zeros(dim, 10, device=dev)
    fb = (torch.randn(10, dim, generator=gen) * cfg.b_init).to(dev)
    stats = RunningStats(dim, cfg.stat_momentum, dev)
    rms = torch.zeros(kch, device=dev)
    targets_all = labels
    if arm == "kp_shuffled":
        targets_all = labels[torch.randperm(len(labels), generator=gen)]
    per_epoch = math.ceil(len(images) / cfg.batch)
    n_steps = cfg.epochs * per_epoch
    step, correct, seen, t0 = 0, 0.0, 0, time.time()
    for ids in _batches(len(images), cfg.batch, cfg.epochs, gen):
        x = layer_input(images[ids], lower, cfg)
        u, act, norm, mask = cosine_topk_parts(x, w, cfg.k)
        m = avg_pool2d(code(u, cfg.mode, cfg.steps), 2)
        f = readout_pool(m)
        stats.update(f)
        fs = (f - stats.mean) / stats.sd
        prob = (fs @ head).softmax(1)
        y = targets_all[ids].to(dev)
        e = prob - one_hot(y, 10).float()
        if step >= n_steps - per_epoch:
            correct += float((prob.argmax(1) == y).sum())
            seen += len(ids)
        lr_step = fs / (cfg.head_eps + (fs * fs).sum(1, keepdim=True))
        d_head = -cfg.head_lr * lr_step.T @ e / len(ids)
        head.mul_(1 - cfg.wd).add_(d_head)
        if arm in ("kp", "kp_shuffled"):
            fb.mul_(1 - cfg.wd).add_(d_head.T)
        elif arm == "transport":  # post-hoc diagnostic: exact weight transport B = H^T
            fb = head.T.clone()
        d_m = grid_unpool((e @ fb) / stats.sd, side, kch)
        d_u = d_m.repeat_interleave(2, 2).repeat_interleave(2, 3) / 4
        a_norm = act.norm(dim=1, keepdim=True).clamp_min(1e-8)
        d_act = (d_u - u * (u * d_u).sum(1, keepdim=True)) / a_norm
        d_cos = d_act * mask / norm
        grad = conv2d_weight(x, w.shape, d_cos, padding=w.shape[-1] // 2) / len(ids)
        rms.mul_(cfg.rms_momentum).add_((1 - cfg.rms_momentum) * grad.flatten(1).pow(2).sum(1))
        denom = (rms / (1 - cfg.rms_momentum ** (step + 1))).sqrt() + 1e-12
        w -= cfg.eta * (1 - step / n_steps) * grad / denom[:, None, None, None]
        w = normalize(w.flatten(1), dim=1).view_as(w)
        step += 1
    return w.cpu(), {
        "arm": arm,
        "steps": step,
        "train_seconds": time.time() - t0,
        "head_train_acc_last_epoch": correct / max(seen, 1),
        "feedback_head_cosine": float(cosine_similarity(fb.flatten(), head.T.flatten(), dim=0)),
        "filter_cosine_to_init_mean": float(
            (w.flatten(1) * w0.to(dev).flatten(1)).sum(1).mean()
        ),
    }


def train_layer_exact(images, labels, lower, w0, cfg: LocalConfig, *, seed: int):
    """Ceiling: autograd gradient of the same local head objective (Adam)."""
    dev = cfg.device
    gen = torch.Generator().manual_seed(seed)
    w = w0.clone().to(dev).requires_grad_(True)
    lower = [v.to(dev) for v in lower]
    kch = w.shape[0]
    side = images.shape[-1] // 2 ** (len(lower) + 1)
    dim = kch * grid_of(side) ** 2
    head = torch.zeros(dim, 10, device=dev, requires_grad=True)
    bias = torch.zeros(10, device=dev, requires_grad=True)
    opt = torch.optim.Adam([w, head, bias], lr=cfg.exact_lr)
    stats = RunningStats(dim, cfg.stat_momentum, dev)
    per_epoch = math.ceil(len(images) / cfg.batch)
    n_steps = cfg.epochs * per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / n_steps)
    step, correct, seen, t0 = 0, 0.0, 0, time.time()
    for ids in _batches(len(images), cfg.batch, cfg.epochs, gen):
        x = layer_input(images[ids], lower, cfg)
        u, _, _, _ = cosine_topk_parts(x, w, cfg.k)
        f = readout_pool(avg_pool2d(u, 2))  # analog forward (IF has no gradient)
        stats.update(f.detach())
        z = ((f - stats.mean) / stats.sd) @ head + bias
        y = labels[ids].to(dev)
        loss = cross_entropy(z, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            w.copy_(normalize(w.flatten(1), dim=1).view_as(w))
        if step >= n_steps - per_epoch:
            correct += float((z.argmax(1) == y).sum())
            seen += len(ids)
        step += 1
    w = w.detach()
    return w.cpu(), {
        "arm": "exact",
        "steps": step,
        "train_seconds": time.time() - t0,
        "head_train_acc_last_epoch": correct / max(seen, 1),
        "filter_cosine_to_init_mean": float(
            (w.flatten(1) * w0.to(dev).flatten(1)).sum(1).mean()
        ),
    }


def build_ladder(images, labels, cfg: LocalConfig, *, arm: str, depth: int, seed: int):
    """Greedy: layer l sample-initialised (shared ``learn_layer(rule='sampled')``) from
    the frozen stack below, then trained by ``arm``, then frozen."""
    weights: list[Tensor] = []
    infos = []
    for layer in range(depth):
        w0, _ = learn_layer(images, weights, layer, rule="sampled", device=cfg.device, seed=seed)
        if arm == "sampled":
            w, info = w0, {"arm": "sampled", "train_seconds": 0.0}
        elif arm == "exact":
            w, info = train_layer_exact(images, labels, weights, w0, cfg, seed=seed * 10 + layer)
        else:
            w, info = train_layer_local(
                images, labels, weights, w0, cfg, arm=arm, seed=seed * 10 + layer
            )
        info["layer"] = layer + 1
        infos.append(info)
        weights.append(w)
    return weights, infos
