"""Layer-local three-factor learning on a STANDARD conv layer (kp_std, dfa_std).

See ``docs/experiments/team_cifar_standard_layer_local.md``.

Same rule as ``snn.local_ladder`` (KP / DFA three-factor, greedy, bottom-up, lower
layers frozen, everything under ``torch.no_grad``; no autograd across layers), but the
cosine top-k / average-pool layer is replaced by the standard block of the R2 CNN:

    c = conv(x, W)                      no bias; 5x5 for L1, 3x3 above; width 256
    z = (c - mu) / sd                   per-channel running mean / var (EMA while
                                        training; recalibrated on 10k training images
                                        after the layer is trained, then frozen);
                                        no learnable affine
    a = relu(z)                         analog
      | if_rate(clamp(z / theta, 0, 1)) spiking: deterministic IF neuron, T steps,
                                        threshold theta, constant drive z
    y = maxpool2(a)

Local head (identical to ``local_ladder``): ``f = readout_pool(y)`` (4x4 grid, or the
full map when smaller), standardised by running EMA statistics, softmax-delta head
``H``; ``e = softmax(f H) - onehot``.  The error goes one step back through ``B``
(10 x F): ``d_f = e B / sd_f``, spread over the readout grid (``grid_unpool``), routed
through the max-pool switches, multiplied by the activation derivative (ReLU: z > 0;
IF: straight-through surrogate 1/theta on 0 < z < theta) and by 1/sd (the running
statistics are treated as constants), and correlated with the presynaptic input:
``dW = conv2d_weight(x, d_c) / batch``.  Per-filter RMS-normalised step, linearly
decaying, filters renormalised to unit norm (scale is irrelevant after the
normalisation).  ``kp``: B receives the head's delta update (Kolen-Pollack) and both
decay; ``dfa``: B fixed random; ``transport``: B = H^T (diagnostic only).

Initialisation: the shared sampled-patch dictionary (``learn_layer(rule="sampled")``
for L1, byte-identical to the old ladder); L2+ use the same sampler applied to the
analog output of the frozen standard stack below.
"""

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import (
    conv2d,
    cosine_similarity,
    max_pool2d,
    max_unpool2d,
    normalize,
    one_hot,
)
from torch.nn.grad import conv2d_weight

from snn.cifar import if_rate, onoff
from snn.cifar_ladder import WIDTH, _sample_columns, grid_of, ksize, learn_layer, readout_pool
from snn.local_ladder import RunningStats, grid_unpool


@dataclass
class StdConfig:
    mode: str = "analog"  # analog (ReLU) | if (IF neuron, surrogate backward)
    steps: int = 4
    theta: float = 2.0
    epochs: int = 2
    batch: int = 128
    eta: float = 0.1
    head_lr: float = 32.0
    head_eps: float = 1.0
    wd: float = 2e-3
    b_init: float = 0.01
    stat_momentum: float = 0.99  # readout-feature EMA (as local_ladder)
    bn_momentum: float = 0.9  # layer normalisation EMA while training
    rms_momentum: float = 0.99
    calib_images: int = 10_000
    device: str = "cpu"


@dataclass
class StdLayer:
    w: Tensor  # [K, C, s, s], unit-norm filters
    mean: Tensor  # [K]
    var: Tensor  # [K]

    def to(self, dev):
        return StdLayer(self.w.to(dev), self.mean.to(dev), self.var.to(dev))

    def state(self) -> dict:
        return {"w": self.w.cpu(), "mean": self.mean.cpu(), "var": self.var.cpu()}


def activation(z: Tensor, mode: str, steps: int, theta: float) -> Tensor:
    if mode == "if":
        return if_rate((z / theta).clamp(0, 1), steps)[0]
    return z.clamp_min(0)


def activation_grad(z: Tensor, mode: str, theta: float) -> Tensor:
    if mode == "if":
        return ((z > 0) & (z < theta)).to(z.dtype) / theta
    return (z > 0).to(z.dtype)


def block_forward(x: Tensor, w: Tensor, mean: Tensor, var: Tensor, mode: str, steps: int,
                  theta: float):
    """Returns (pooled output, pre-activation z, max-pool indices)."""
    c = conv2d(x, w, padding=w.shape[-1] // 2)
    z = (c - mean[None, :, None, None]) / (var[None, :, None, None] + 1e-5).sqrt()
    a = activation(z, mode, steps, theta)
    y, idx = max_pool2d(a, 2, return_indices=True)
    return y, z, idx


def code_input(p: Tensor, mode: str, steps: int) -> Tensor:
    return if_rate(p, steps)[0] if mode == "if" else p


@torch.no_grad()
def std_forward(p: Tensor, layers: list[StdLayer], cfg: StdConfig, mode: str | None = None,
                ) -> list[Tensor]:
    """ON/OFF probabilities -> list of pooled maps, one per layer (frozen stats)."""
    mode = mode or cfg.mode
    x = code_input(p, mode, cfg.steps)
    outs = []
    for layer in layers:
        x, _, _ = block_forward(x, layer.w, layer.mean, layer.var, mode, cfg.steps, cfg.theta)
        outs.append(x)
    return outs


@torch.no_grad()
def layer_input(images: Tensor, lower: list[StdLayer], cfg: StdConfig) -> Tensor:
    p = onoff(images.to(cfg.device))
    if not lower:
        return code_input(p, cfg.mode, cfg.steps)
    return std_forward(p, lower, cfg)[-1]


class LayerInputCache:
    """Frozen lower-layer output for every training image, computed once.

    Greedy training recomputes the frozen layers below the one being trained on every
    minibatch; this computes them once and serves ``layer_input(images[ids], lower, cfg)``
    from memory. In IF mode the layer output is ``count / steps`` with an integer count,
    so it is stored losslessly as uint8 counts. Analog outputs are cached as float32 only
    when they fit in ``max_bytes``; otherwise (and for layer 1, whose input is cheap) the
    cache falls back to computing ``layer_input`` directly.
    """

    def __init__(self, images: Tensor, lower: list[StdLayer], cfg: StdConfig, *,
                 chunk: int = 500, max_bytes: float = 6e9):
        self.images, self.lower, self.cfg = images, lower, cfg
        self.data: Tensor | None = None
        if not lower:
            return
        probe = layer_input(images[:1], lower, cfg)
        per_image = probe[0].numel()
        lossless = cfg.mode == "if"
        nbytes = per_image * len(images) * (1 if lossless else 4)
        if nbytes > max_bytes:
            return
        data = torch.empty((len(images), *probe.shape[1:]),
                           dtype=torch.uint8 if lossless else torch.float32)
        for start in range(0, len(images), chunk):
            x = layer_input(images[start:start + chunk], lower, cfg)
            if lossless:
                counts = (x * cfg.steps).round()
                if not torch.equal(counts / cfg.steps, x):
                    raise ValueError("IF layer output is not count / steps")
                data[start:start + chunk] = counts.to(torch.uint8).cpu()
            else:
                data[start:start + chunk] = x.cpu()
        self.data = data

    def __call__(self, ids: Tensor) -> Tensor:
        if self.data is None:
            return layer_input(self.images[ids], self.lower, self.cfg)
        x = self.data[ids].to(self.cfg.device)
        if self.data.dtype == torch.uint8:
            return x.float() / self.cfg.steps
        return x


def local_weight_grad(x: Tensor, w: Tensor, z: Tensor, idx: Tensor, d_y: Tensor, var: Tensor,
                      mode: str, theta: float) -> Tensor:
    """Local backward of one block: max-pool switches, activation derivative, 1/sd."""
    d_a = max_unpool2d(d_y, idx, 2, output_size=z.shape[-2:])
    d_z = d_a * activation_grad(z, mode, theta)
    d_c = d_z / (var[None, :, None, None] + 1e-5).sqrt()
    return conv2d_weight(x, w.shape, d_c, padding=w.shape[-1] // 2)


@torch.no_grad()
def calibrate(images: Tensor, lower: list[StdLayer], w: Tensor, cfg: StdConfig, n: int,
              seed: int) -> tuple[Tensor, Tensor]:
    """Exact per-channel mean / var of conv(x, w) over ``n`` training images."""
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randperm(len(images), generator=gen)[:n]
    s1 = torch.zeros(w.shape[0], dtype=torch.float64)  # CPU float64 (MPS has none)
    s2 = torch.zeros_like(s1)
    count = 0
    for part in ids.split(500):
        x = layer_input(images[part], lower, cfg)
        c = conv2d(x, w, padding=w.shape[-1] // 2)
        s1 += c.sum((0, 2, 3)).cpu().double()
        s2 += (c * c).sum((0, 2, 3)).cpu().double()
        count += c.numel() // c.shape[1]
    mean = s1 / count
    var = (s2 / count - mean * mean).clamp_min(0)
    return mean.float().to(cfg.device), var.float().to(cfg.device)


@torch.no_grad()
def sampled_dictionary(images: Tensor, lower: list[StdLayer], layer: int, cfg: StdConfig,
                       seed: int, width: int = WIDTH) -> Tensor:
    """Sampled-patch init.  L1: the shared ``learn_layer(rule='sampled')`` (identical to the
    old ladder); L2+: the same sampler on the analog output of the standard stack below."""
    if layer == 0:
        w, _ = learn_layer(images, [], 0, rule="sampled", device=cfg.device, seed=seed)
        return w
    s = ksize(layer)
    cin = lower[-1].w.shape[0]
    gen = torch.Generator().manual_seed(seed * 1000 + layer)
    ids = torch.randint(len(images), (4 * width,), generator=gen)
    dev_lower = [v.to(cfg.device) for v in lower]
    code = std_forward(onoff(images[ids].to(cfg.device)), dev_lower, cfg, mode="analog")[-1]
    init = _sample_columns(code, s, 1, gen)
    w = normalize(init[torch.randperm(len(init), generator=gen)[:width]], dim=1)
    return w.view(width, cin, s, s).cpu()


def _batches(n, batch, epochs, gen):
    for _ in range(epochs):
        yield from torch.randperm(n, generator=gen).split(batch)


@torch.no_grad()
def train_layer_std(images, labels, lower, w0, cfg: StdConfig, *, arm: str, seed: int):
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
    bn_mean = torch.zeros(kch, device=dev)
    bn_var = torch.ones(kch, device=dev)
    rms = torch.zeros(kch, device=dev)
    per_epoch = math.ceil(len(images) / cfg.batch)
    n_steps = cfg.epochs * per_epoch
    step, correct, seen, t0 = 0, 0.0, 0, time.time()
    inputs = LayerInputCache(images, lower, cfg)
    for ids in _batches(len(images), cfg.batch, cfg.epochs, gen):
        x = inputs(ids)
        c = conv2d(x, w, padding=w.shape[-1] // 2)
        bm, bv = c.mean((0, 2, 3)), c.var((0, 2, 3), unbiased=False)
        if step == 0:
            bn_mean, bn_var = bm, bv
        else:
            bn_mean = cfg.bn_momentum * bn_mean + (1 - cfg.bn_momentum) * bm
            bn_var = cfg.bn_momentum * bn_var + (1 - cfg.bn_momentum) * bv
        y, z, idx = block_forward(x, w, bn_mean, bn_var, cfg.mode, cfg.steps, cfg.theta)
        f = readout_pool(y)
        stats.update(f)
        fs = (f - stats.mean) / stats.sd
        prob = (fs @ head).softmax(1)
        t = labels[ids].to(dev)
        e = prob - one_hot(t, 10).float()
        if step >= n_steps - per_epoch:
            correct += float((prob.argmax(1) == t).sum())
            seen += len(ids)
        lr_step = fs / (cfg.head_eps + (fs * fs).sum(1, keepdim=True))
        d_head = -cfg.head_lr * lr_step.T @ e / len(ids)
        head.mul_(1 - cfg.wd).add_(d_head)
        if arm == "kp_std":
            fb.mul_(1 - cfg.wd).add_(d_head.T)
        elif arm == "transport_std":
            fb = head.T.clone()
        elif arm != "dfa_std":
            raise ValueError(arm)
        d_y = grid_unpool((e @ fb) / stats.sd, y.shape[-1], kch)
        grad = local_weight_grad(x, w, z, idx, d_y, bn_var, cfg.mode, cfg.theta) / len(ids)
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


def build_std_ladder(images, labels, cfg: StdConfig, *, arm: str, depth: int, seed: int,
                     resume: list[dict] | None = None, on_layer=None):
    """Greedy bottom-up.  ``arm`` in kp_std | dfa_std | sampled_std | transport_std.
    ``resume``: already-finished layer states (skipped); ``on_layer(states, infos)`` is
    called after every layer (checkpointing)."""
    layers: list[StdLayer] = []
    infos: list[dict] = []
    for st in resume or []:
        layers.append(StdLayer(st["w"], st["mean"], st["var"]))
        infos.append(st["info"])
    for layer in range(len(layers), depth):
        w0 = sampled_dictionary(images, layers, layer, cfg, seed)
        if arm == "sampled_std":
            w, info = w0, {"arm": arm, "train_seconds": 0.0}
        else:
            w, info = train_layer_std(images, labels, layers, w0, cfg, arm=arm,
                                      seed=seed * 10 + layer)
        mean, var = calibrate(images, [v.to(cfg.device) for v in layers], w.to(cfg.device),
                              cfg, cfg.calib_images, seed * 10 + layer)
        info["layer"] = layer + 1
        infos.append(info)
        layers.append(StdLayer(w, mean.cpu(), var.cpu()))
        if on_layer is not None:
            on_layer([{**v.state(), "info": i} for v, i in zip(layers, infos)], infos)
    return layers, infos


@torch.no_grad()
def encode_std(images: Tensor, layers: list[StdLayer], cfg: StdConfig, *, mode: str,
               batch: int = 500) -> Tensor:
    """uint8 images -> float16 CPU features (every layer's pooled map on the readout grid)."""
    layers = [v.to(cfg.device) for v in layers]
    feats = []
    for chunk in images.split(batch):
        outs = std_forward(onoff(chunk.to(cfg.device)), layers, cfg, mode=mode)
        feats.append(torch.cat([readout_pool(o) for o in outs], 1).half().cpu())
    return torch.cat(feats)
