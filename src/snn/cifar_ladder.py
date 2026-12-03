"""Team CIFAR-10 reference ladder: shared architecture, coding, readout and arms.

Architecture family (depth D in 1..4), shared with the local-learning ladder:
    input: 6-channel ON/OFF LCN probabilities (``snn.cifar.onoff``), 32x32
    L1 = 5x5 conv, width 256; L2..L4 = 3x3 conv, width 256; 2x2 average pooling
    after every layer (32 -> 16 -> 8 -> 4 -> 2).
Local / cosine layers: unit-norm filters, cosine to the input patch, per-location
top-k evidence (k-th minus (k+1)-th cosine, k = 8), per-location unit norm
(experiment-032 rule).  Top-k and the per-location norm are disclosed centralised
operations, not a spiking inhibitory circuit.

Readout features (all arms): every layer's pooled output map, average-pooled to a
``min(4, side)`` grid, concatenated over layers.  Readout = repo softmax-delta
(normalised, output-local cross-entropy delta) rule on train-standardised features.

Spiking mode ``"if"``: the input probabilities and each layer's (post top-k) activity
are coded by a deterministic IF neuron over T steps with constant drive (the
layer integrates its full input window before firing: layer-sequential, not
step-streamed).  The message passed on is the 2x2 average of spike rates.
"""

import math
import time
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn.functional import (
    adaptive_avg_pool2d,
    avg_pool2d,
    conv2d,
    cross_entropy,
    normalize,
    one_hot,
    unfold,
)

from snn.cifar import if_rate, onoff

WIDTH = 256
K = 8
IN_CH = 6


def ksize(layer: int) -> int:
    return 5 if layer == 0 else 3


def grid_of(side: int) -> int:
    return min(4, side)


def cos_topk(x: Tensor, w: Tensor, k: int = K) -> Tensor:
    """Per-location cosine top-k evidence, unit-normalised per location.

    ``w`` is ``[K, C, s, s]`` (normalised here).  Differentiable (hard top-k).
    """
    w = normalize(w.flatten(1), dim=1).view_as(w)
    pad = w.shape[-1] // 2
    # convs may run in fp16 under autocast; everything after them is fp32
    # (fp16 eps underflow gave NaN gradients through sqrt / normalize).
    scores = conv2d(x, w, padding=pad).float()
    ones = torch.ones(1, x.shape[1], w.shape[-1], w.shape[-1], device=x.device, dtype=x.dtype)
    norm = conv2d(x * x, ones, padding=pad).float().clamp_min(0).add(1e-8).sqrt()
    cosine = scores / norm
    values, indices = cosine.topk(k + 1, dim=1)
    evidence = (values[:, :k] - values[:, k:]).clamp_min(0)
    act = torch.zeros_like(cosine).scatter(1, indices[:, :k], evidence)
    return normalize(act, dim=1, eps=1e-8)


def readout_pool(x: Tensor) -> Tensor:
    return adaptive_avg_pool2d(x, grid_of(x.shape[-1])).flatten(1)


def feature_dim(depth: int, width: int = WIDTH) -> int:
    side, total = 32, 0
    for _ in range(depth):
        side //= 2
        total += width * grid_of(side) ** 2
    return total


# ---------------------------------------------------------------- local (frozen) nets


@torch.no_grad()
def local_forward(
    p: Tensor, weights: list[Tensor], *, mode: str = "analog", steps: int = 4,
    stop: int | None = None,
) -> tuple[list[Tensor], dict]:
    """Run cosine top-k layers on probabilities ``p``.

    Returns the list of post-pool maps (one per layer up to ``stop``) and spike
    statistics summed over the batch (IF mode: actual counts; analog: expected
    counts ``rate * steps``).
    """
    stats = {"input_spikes": 0.0, "layer_spikes": [], "events": []}
    x, count = if_rate(p, steps) if mode == "if" else (p, p * steps)
    spikes_in = float(count.sum())
    stats["input_spikes"] = spikes_in
    outs = []
    for i, w in enumerate(weights[:stop]):
        # dense-conv fan-out of every presynaptic spike: K maps x s^2 offsets
        stats["events"].append(spikes_in * w.shape[0] * w.shape[-1] ** 2)
        a = cos_topk(x, w)
        a, count = if_rate(a, steps) if mode == "if" else (a, a * steps)
        spikes_in = float(count.sum())
        stats["layer_spikes"].append(spikes_in)
        x = avg_pool2d(a, 2)
        outs.append(x)
    return outs, stats


def merge_stats(total: dict | None, new: dict) -> dict:
    if total is None:
        return {k: (list(v) if isinstance(v, list) else v) for k, v in new.items()}
    for key, value in new.items():
        if isinstance(value, list):
            total[key] = [a + b for a, b in zip(total[key], value)]
        else:
            total[key] += value
    return total


def per_image(stats: dict, n: int) -> dict:
    return {
        "input_spikes_per_image": stats["input_spikes"] / n,
        "layer_spikes_per_image": [v / n for v in stats["layer_spikes"]],
        "feature_spikes_per_image": sum(stats["layer_spikes"]) / n,
        "synaptic_events_per_image_by_layer": [v / n for v in stats["events"]],
        "synaptic_events_per_image": sum(stats["events"]) / n,
    }


@torch.no_grad()
def encode_local(
    images: Tensor, weights: list[Tensor], *, mode: str, device, batch: int = 500,
    steps: int = 4,
) -> tuple[Tensor, dict]:
    """uint8 images -> float16 CPU readout features + per-image spike stats."""
    weights = [w.to(device) for w in weights]
    feats, total = [], None
    for chunk in images.split(batch):
        outs, stats = local_forward(onoff(chunk.to(device)), weights, mode=mode, steps=steps)
        feats.append(torch.cat([readout_pool(o) for o in outs], 1).half().cpu())
        total = merge_stats(total, stats)
    return torch.cat(feats), per_image(total, len(images))


def _sample_columns(x: Tensor, size: int, per_image: int, gen: torch.Generator) -> Tensor:
    cols = unfold(x, size, padding=size // 2)  # [B, C*s*s, L]
    b, _, locs = cols.shape
    where = torch.randint(locs, (b, per_image), generator=gen).to(x.device)
    rows = torch.arange(b, device=x.device)[:, None].expand_as(where)
    patches = cols.permute(0, 2, 1)[rows, where].reshape(-1, cols.shape[1])
    return patches[patches.norm(dim=1) > 1e-6]


@torch.no_grad()
def learn_layer(
    images: Tensor, lower: list[Tensor], layer: int, *, rule: str, device, seed: int,
    width: int = WIDTH, images_per_pass: int = 20_000, passes: int = 1,
    per_image_patches: int = 50, chunk: int = 500, batch: int = 1000, lr: float = 0.2,
) -> tuple[Tensor, dict]:
    """Dictionary for layer ``layer`` on the frozen analog code of ``lower`` layers.

    rule: "random" (unit-norm Gaussian), "sampled" (random patches of the previous
    frozen code), "instar" (winner-only instar, initialised from sampled patches).
    """
    cin = IN_CH if layer == 0 else lower[-1].shape[0]
    s = ksize(layer)
    gen = torch.Generator().manual_seed(seed * 1000 + layer)
    if rule == "random":
        w = normalize(torch.randn(width, cin * s * s, generator=gen), dim=1)
        return w.view(width, cin, s, s), {}
    lower = [w.to(device) for w in lower]

    def code(ids: Tensor) -> Tensor:
        p = onoff(images[ids].to(device))
        if not lower:
            return p
        outs, _ = local_forward(p, lower, mode="analog")
        return outs[-1]

    ids = torch.randint(len(images), (4 * width,), generator=gen)
    init = _sample_columns(code(ids), s, 1, gen)
    w = normalize(init[torch.randperm(len(init), generator=gen)[:width]], dim=1)
    if rule == "sampled":
        return w.view(width, cin, s, s).cpu(), {}
    wins = torch.zeros(width, device=device)
    seen = 0
    for _ in range(passes):
        order = torch.randint(len(images), (images_per_pass,), generator=gen)
        for part in order.split(chunk):
            patches = normalize(_sample_columns(code(part), s, per_image_patches, gen), dim=1)
            perm = torch.randperm(len(patches), generator=gen).to(device)
            for b in perm.split(batch):
                sample = patches[b]
                seen += len(sample)
                winners = (sample @ w.T).argmax(1)
                totals = torch.zeros_like(w).index_add_(0, winners, sample)
                counts = torch.bincount(winners, minlength=width).to(w.dtype)
                wins += counts
                on = counts > 0
                w[on] += lr * (totals[on] / counts[on, None] - w[on])
                w = normalize(w, dim=1)
    stats = {
        "patches_seen": seen,
        "never_won": int((wins == 0).sum()),
        "max_win_share": float(wins.max() / wins.sum()),
    }
    return w.view(width, cin, s, s).cpu(), stats


# ---------------------------------------------------------------- backprop nets


class CosineTopK(nn.Module):
    def __init__(self, cin: int, cout: int, size: int, k: int = K):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.randn(cout, cin, size, size))

    def forward(self, x: Tensor) -> Tensor:
        return cos_topk(x, self.weight, self.k)


class LadderNet(nn.Module):
    """``kind="wta"``: R1 (cosine top-k layers + avg pool).  ``kind="cnn"``: R2
    (conv + BN + ReLU + max pool).  Head: linear on the shared readout geometry."""

    def __init__(self, depth: int, kind: str, width: int = WIDTH):
        super().__init__()
        self.kind = kind
        layers = []
        cin = IN_CH
        for i in range(depth):
            s = ksize(i)
            if kind == "wta":
                layers.append(nn.Sequential(CosineTopK(cin, width, s), nn.AvgPool2d(2)))
            else:
                layers.append(nn.Sequential(
                    nn.Conv2d(cin, width, s, padding=s // 2, bias=False),
                    nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
                ))
            cin = width
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(feature_dim(depth, width), 10)

    def maps(self, p: Tensor, mode: str = "analog", steps: int = 4) -> list[Tensor]:
        if self.kind == "wta" and mode == "if":
            weights = [layer[0].weight for layer in self.layers]
            outs, _ = local_forward(p, weights, mode="if", steps=steps)
            return outs
        outs = []
        x = p
        for layer in self.layers:
            x = layer(x)
            outs.append(x)
        return outs

    def features(self, p: Tensor, mode: str = "analog") -> Tensor:
        return torch.cat([readout_pool(o) for o in self.maps(p, mode)], 1)

    def forward(self, p: Tensor) -> Tensor:
        return self.head(self.features(p))


def train_backprop(
    model: LadderNet, x: Tensor, y: Tensor, *, epochs: int, lr: float, wd: float,
    device, seed: int, batch: int = 128, log: Callable[[str], None] = print,
    eval_fn: Callable[[], float] | None = None,
) -> dict:
    """AdamW + per-step cosine schedule, cross-entropy, no augmentation."""
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_epoch = math.ceil(len(x) / batch)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    gen = torch.Generator().manual_seed(seed)
    start = time.time()
    history = []
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for ids in torch.randperm(len(x), generator=gen).split(batch):
            p = onoff(x[ids].to(device))
            # fp16 autocast on MPS for training speed (disclosed); fp32 master weights
            with torch.autocast("mps", dtype=torch.float16, enabled=str(device) == "mps"):
                loss = cross_entropy(model(p).float(), y[ids].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach()) * len(ids)
        entry = {"epoch": epoch + 1, "loss": loss_sum / len(x), "time_s": time.time() - start}
        if eval_fn is not None and (epoch + 1 == epochs or (epoch + 1) % 5 == 0):
            entry["val_head_acc"] = eval_fn()
        history.append(entry)
        log(f"  epoch {entry}")
    model.eval()
    return {"history": history, "train_time_s": time.time() - start}


@torch.no_grad()
def head_accuracy(model: LadderNet, x: Tensor, y: Tensor, device, batch: int = 500) -> float:
    model.eval()
    correct = 0
    for xs, ys in zip(x.split(batch), y.split(batch)):
        correct += int((model(onoff(xs.to(device))).argmax(1).cpu() == ys).sum())
    return 100 * correct / len(x)


@torch.no_grad()
def encode_model(
    model: LadderNet, images: Tensor, *, mode: str, device, batch: int = 500
) -> tuple[Tensor, dict | None]:
    model.eval().to(device)
    if model.kind == "wta":
        weights = [layer[0].weight.detach() for layer in model.layers]
        return encode_local(images, weights, mode=mode, device=device, batch=batch)
    feats = [model.features(onoff(c.to(device))).half().cpu() for c in images.split(batch)]
    return torch.cat(feats), None


# ---------------------------------------------------------------- shared readout


@torch.no_grad()
def softmax_delta_readout(
    h_train: Tensor, y_train: Tensor, evals: dict[str, tuple[Tensor, Tensor]], *,
    epochs: int = 20, lr: float = 0.5, eps: float = 1.0, batch: int = 128, seed: int = 0,
    device="cpu",
) -> dict:
    """Repo softmax-delta rule (``nlms_readout(softmax=True)``) on standardised features.

    dW = lr * h (t - softmax(hW)) / (eps + ||h||^2), minibatch-averaged.
    Standardisation uses training-split mean/std (one-time affine, disclosed).
    Returns accuracy (%) per eval split.
    """
    hf = h_train.float()
    mean = hf.mean(0)
    std = hf.std(0)
    std = torch.where(std > 1e-6, std, torch.ones_like(std))
    del hf
    mean, std = mean.to(device), std.to(device)

    def prep(h: Tensor) -> Tensor:
        return (h.to(device).float() - mean) / std

    gen = torch.Generator().manual_seed(seed)
    w = torch.zeros(h_train.shape[1], 10, device=device)
    targets = one_hot(y_train, 10).float()
    for _ in range(epochs):
        for ids in torch.randperm(len(h_train), generator=gen).split(batch):
            pre = prep(h_train[ids])
            out = (pre @ w).softmax(1)
            step = pre / (eps + (pre * pre).sum(1, keepdim=True))
            w += lr * step.T @ (targets[ids].to(device) - out) / len(ids)
    if not torch.isfinite(w).all():
        raise FloatingPointError("readout diverged")
    result = {}
    for name, (h, y) in evals.items():
        correct = 0
        for hs, ys in zip(h.split(2000), y.split(2000)):
            correct += int(((prep(hs) @ w).argmax(1).cpu() == ys).sum())
        result[name] = 100 * correct / len(h)
    return result


READOUT = {"rule": "softmax-delta (normalised)", "epochs": 20, "lr": 0.5, "eps": 1.0,
           "batch": 128, "standardise": "train mean/std"}
