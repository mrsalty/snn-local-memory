"""Backprop ceilings for the CIFAR-10 depth ladder (R1', R2-long).

See ``docs/experiments/team_cifar_backprop_ceilings.md``.

* ``cos_topk_st``: the exact forward of ``snn.cifar_ladder.cos_topk`` (hard top-k
  evidence, per-location unit norm) with a straight-through softplus surrogate so the
  gradient reaches every channel: ``soft = tau*softplus((cos - c_{k+1})/tau)``,
  ``act = soft + (hard - soft).detach()``.
* ``sampled_init``: the R3-sampled dictionary of a seed (``learn_layer(rule="sampled")``
  greedily on the sampled lower layers), scaled by sqrt(fan-in).
* ``train_resumable``: AdamW + per-step cosine, fp32, checkpoint every epoch.
"""

import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.functional import conv2d, cross_entropy, normalize, relu, softplus

from snn.cifar import onoff
from snn.cifar_ladder import K, LadderNet, learn_layer


def cos_topk_st(x: Tensor, w: Tensor, k: int = K, tau: float = 0.1) -> Tensor:
    w = normalize(w.flatten(1), dim=1).view_as(w)
    pad = w.shape[-1] // 2
    scores = conv2d(x, w, padding=pad)
    ones = torch.ones(1, x.shape[1], w.shape[-1], w.shape[-1], device=x.device, dtype=x.dtype)
    norm = conv2d(x * x, ones, padding=pad).clamp_min(0).add(1e-8).sqrt()
    cosine = scores / norm
    values, indices = cosine.topk(k + 1, dim=1)
    thr = values[:, k:k + 1]
    margin = cosine - thr
    # hard forward exactly as cos_topk: evidence on the top-k indices only (ties safe)
    mask = torch.zeros_like(cosine).scatter(1, indices[:, :k], 1.0)
    hard = relu(margin) * mask
    soft = tau * softplus(margin / tau)
    act = soft + (hard - soft).detach()
    return normalize(act, dim=1, eps=1e-8)


class CosineTopKST(nn.Module):
    def __init__(self, weight: Tensor, k: int = K, tau: float = 0.1):
        super().__init__()
        self.k, self.tau = k, tau
        self.weight = nn.Parameter(weight.clone())

    def forward(self, x: Tensor) -> Tensor:
        return cos_topk_st(x, self.weight, self.k, self.tau)


def sampled_init(images: Tensor, depth: int, *, seed: int, device) -> list[Tensor]:
    weights: list[Tensor] = []
    for layer in range(depth):
        w, _ = learn_layer(images, weights, layer, rule="sampled", device=device, seed=seed)
        weights.append(w)
    return weights


def build_r1prime(images: Tensor, depth: int, *, seed: int, device, tau: float) -> LadderNet:
    """LadderNet(kind="wta") with its cosine layers replaced by ST layers, sampled init."""
    torch.manual_seed(seed)
    model = LadderNet(depth, "wta")
    for layer, w in zip(model.layers, sampled_init(images, depth, seed=seed, device=device)):
        fan_in = w[0].numel()
        layer[0] = CosineTopKST(w * math.sqrt(fan_in), tau=tau)
    return model


def train_resumable(
    model: nn.Module, x: Tensor, y: Tensor, *, epochs: int, lr: float, wd: float, device,
    seed: int, ckpt: Path, batch: int = 128, log: Callable[[str], None] = print,
    eval_fn: Callable[[], float] | None = None, max_steps: int | None = None,
) -> dict:
    """AdamW + per-step cosine to 0, fp32, cross-entropy; checkpoint each epoch."""
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_epoch = math.ceil(len(x) / batch)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    gen = torch.Generator().manual_seed(seed)
    history, start_epoch, elapsed = [], 0, 0.0
    part = ckpt.with_suffix(".partial.pt")
    if part.exists():
        st = torch.load(part, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"])
        history, start_epoch, elapsed = st["history"], st["epoch"], st["elapsed"]
        log(f"resumed {part.name} at epoch {start_epoch}")
    t0 = time.time()
    steps = 0
    for epoch in range(start_epoch, epochs):
        model.train()
        loss_sum, seen = 0.0, 0
        for ids in torch.randperm(len(x), generator=gen).split(batch):
            p = onoff(x[ids].to(device))
            loss = cross_entropy(model(p), y[ids].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach()) * len(ids)
            seen += len(ids)
            steps += 1
            if max_steps is not None and steps >= max_steps:
                return {"smoke_steps": steps, "smoke_s": time.time() - t0}
        if not math.isfinite(loss_sum):
            raise FloatingPointError(f"non-finite loss at epoch {epoch + 1}")
        entry = {"epoch": epoch + 1, "loss": loss_sum / seen,
                 "time_s": elapsed + time.time() - t0}
        if eval_fn is not None and ((epoch + 1) % 5 == 0 or epoch + 1 == epochs):
            entry["val_head_acc"] = eval_fn()
            model.train()
        history.append(entry)
        log(f"  epoch {entry}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "gen": gen.get_state(),
                    "history": history, "epoch": epoch + 1,
                    "elapsed": elapsed + time.time() - t0}, part.with_suffix(".tmp"))
        part.with_suffix(".tmp").replace(part)  # atomic: a power loss never corrupts it
    model.eval()
    return {"history": history, "train_time_s": elapsed + time.time() - t0}
