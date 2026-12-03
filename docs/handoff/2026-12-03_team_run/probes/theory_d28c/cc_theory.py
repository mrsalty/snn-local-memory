"""Experiment 032: convolutional spike-trace competitive patch features.

Pipeline (all encoder learning is label-free and winner-only):

1. Retina stage: each pixel is centred on the mean of its 5x5 neighbourhood and
   divided by that neighbourhood's deviation norm + eps (local contrast
   normalisation).  Positive / negative parts, times a fixed gain and clipped to
   [0, 1], are the firing probabilities of an ON and an OFF Bernoulli channel.
2. Presynaptic traces: ``trace(t) = decay * trace(t-1) + spike(t)``.
3. Dictionary: K unit-norm 2x5x5 prototypes, initialised from sampled training
   patches.  For each sampled patch the prototype with the highest cosine to the
   patch's mean trace wins and only winners move towards their patches (the
   experiment-025 instar rule, minibatch-averaged per winner).  Patches with no
   input spikes cause no postsynaptic activity and therefore no update.
4. Encoding: shared-weight (stride-1, padding 2) convolution of the trace with
   the prototypes.  At each location the top-k of K maps survive, with evidence
   equal to their cosine minus the (k+1)-th cosine (experiment-024 rule), then
   unit-normalised per location.  Activity is averaged over time steps and
   sum-pooled on a coarse grid.

The top-k across maps and the per-location normalisation are disclosed,
centralised operations; they are not a spiking inhibitory circuit.  Feature
outputs are graded evidence, not emitted spike counts.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import avg_pool2d, conv2d, normalize, one_hot, unfold

PATCH = 5
PAD = PATCH // 2


def onoff_probabilities(images: Tensor, *, gain: float = 2.0, eps: float = 10 / 255) -> Tensor:
    """Return ON/OFF spike probabilities ``[B, 2, H, W]`` from images in [0, 1]."""
    if images.ndim != 3 or torch.any((images < 0) | (images > 1)):
        raise ValueError("images must be [B, H, W] with entries in [0, 1]")
    x = images[:, None]
    n = PATCH * PATCH
    # count_include_pad keeps a fixed 25-pixel neighbourhood (zero beyond borders).
    mean = avg_pool2d(x, PATCH, stride=1, padding=PAD, count_include_pad=True)
    square = avg_pool2d(x * x, PATCH, stride=1, padding=PAD, count_include_pad=True)
    # sum_j (I_j - m)^2 over the neighbourhood = n * (E[I^2] - m^2)
    norm = (n * (square - mean * mean)).clamp_min(0).sqrt()
    z = (x - mean) / (norm + eps)
    return torch.cat([(gain * z).clamp(0, 1), (-gain * z).clamp(0, 1)], dim=1)


def spike_traces(
    probabilities: Tensor,
    *,
    steps: int,
    decay: float,
    generator: torch.Generator | None,
    analog: bool = False,
) -> Iterator[tuple[Tensor, int]]:
    """Yield ``(trace, input_spike_count)`` after each Bernoulli time step.

    ``analog=True`` (conv2-stack control) replaces the Bernoulli draw by its
    expectation, ``spike(t) = p``; the reported count is then the expected count.
    """
    if steps <= 0 or not 0.0 <= decay < 1.0:
        raise ValueError("positive steps and decay in [0, 1) required")
    trace = torch.zeros_like(probabilities)
    for _ in range(steps):
        if analog:
            spikes = probabilities
        else:
            spikes = (
                torch.rand(
                    probabilities.shape,
                    generator=generator,
                    device=probabilities.device,
                    dtype=probabilities.dtype,
                )
                < probabilities
            )
        trace.mul_(decay).add_(spikes.to(trace.dtype))
        yield trace, float(spikes.sum()) if analog else int(spikes.sum())


def mean_trace(probabilities, *, steps, decay, generator, analog=False) -> Tensor:
    total = torch.zeros_like(probabilities)
    for trace, _ in spike_traces(
        probabilities, steps=steps, decay=decay, generator=generator, analog=analog
    ):
        total += trace
    return total / steps


def sample_patches(evidence: Tensor, count: int, generator: torch.Generator | None) -> Tensor:
    """Pick ``count`` uniformly located 50-d patches from ``[B, 2, H, W]`` maps."""
    columns = unfold(evidence, PATCH, padding=PAD)  # [B, 50, H*W]
    batch, _, locations = columns.shape
    device = evidence.device
    image = torch.randint(batch, (count,), generator=generator, device=device)
    where = torch.randint(locations, (count,), generator=generator, device=device)
    return columns[image, :, where]


def _nonempty(patches: Tensor) -> Tensor:
    return patches[patches.norm(dim=1) > 0]


@torch.no_grad()
def learn_dictionary(
    images: Tensor,
    *,
    width: int = 128,
    patches: int = 1_000_000,
    passes: int = 2,
    batch: int = 1000,
    lr: float = 0.2,
    steps: int = 8,
    decay: float = 0.8,
    gain: float = 2.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    analog: bool = False,
) -> tuple[Tensor, dict]:
    """Learn ``[K, 2, 5, 5]`` unit-norm prototypes with the winner-only instar rule.

    ``passes`` repeats a fresh draw of ``patches`` patches (new spike samples).
    With ``passes=0`` the sampled-patch initialisation is returned unchanged.
    """
    if images.ndim != 3:
        raise ValueError("images must be [N, H, W]")
    cpu = torch.Generator().manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    def draw(count: int) -> Tensor:
        ids = torch.randint(len(images), (count,), generator=cpu)
        probability = onoff_probabilities(images[ids].to(device), gain=gain)
        evidence = mean_trace(
            probability, steps=steps, decay=decay, generator=gen, analog=analog
        )
        return sample_patches(evidence, count, gen)

    initial = torch.empty(0, 2 * PATCH * PATCH, device=device)
    while len(initial) < width:
        initial = torch.cat([initial, _nonempty(draw(4 * width))])
    weights = normalize(initial[:width], dim=1)
    wins = torch.zeros(width, device=device)
    seen = 0
    for _ in range(passes):
        for _ in range(patches // batch):
            sample = _nonempty(draw(batch))
            seen += len(sample)
            if not len(sample):
                continue
            sample = normalize(sample, dim=1)
            winners = (sample @ weights.T).argmax(1)
            totals = torch.zeros_like(weights).index_add_(0, winners, sample)
            counts = torch.bincount(winners, minlength=width).to(weights.dtype)
            wins += counts
            active = counts > 0
            weights[active] += lr * (totals[active] / counts[active, None] - weights[active])
            weights = normalize(weights, dim=1)
    stats = {
        "nonempty_patches_used": seen,
        "never_won": int((wins == 0).sum()) if passes else None,
        "max_win_share": float(wins.max() / wins.sum().clamp_min(1)) if passes else None,
    }
    return weights.reshape(width, 2, PATCH, PATCH), stats


def random_filters(width: int, *, seed: int, device="cpu") -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    weights = normalize(torch.randn(width, 2 * PATCH * PATCH, generator=generator), dim=1)
    return weights.reshape(width, 2, PATCH, PATCH).to(device)


def competitive_activity(trace: Tensor, weights: Tensor, winners: int) -> Tensor:
    """Per-location k-WTA evidence ``[B, K, H, W]`` (024 rule, applied per location).

    ``weights`` is ``[K, C, p, p]`` with odd ``p``; stride 1, padding ``p // 2``.
    """
    if not 1 <= winners < len(weights):
        raise ValueError("winners must be positive and smaller than K")
    size = weights.shape[-1]
    pad = size // 2
    scores = conv2d(trace, weights, padding=pad)
    ones = torch.ones(1, trace.shape[1], size, size, device=trace.device, dtype=trace.dtype)
    norm = conv2d(trace * trace, ones, padding=pad).clamp_min(0).sqrt()
    cosine = torch.where(norm > 0, scores / norm.clamp_min(1e-12), torch.zeros_like(scores))
    values, indices = cosine.topk(winners + 1, dim=1)
    evidence = (values[:, :winners] - values[:, -1:]).clamp_min(0)
    ties = (evidence.sum(1, keepdim=True) == 0).expand_as(evidence)
    evidence = torch.where(ties, values[:, :winners].clamp_min(0), evidence)
    activity = torch.zeros_like(cosine).scatter_(1, indices[:, :winners], evidence)
    return normalize(activity, dim=1)


@dataclass
class EncodeStats:
    images: int = 0
    input_spikes: int = 0
    active_units: float = 0.0  # sum over images of nonzero (unit, location) pairs
    active_locations: float = 0.0

    def summary(self, width: int, steps: int, side: int = 28) -> dict:
        per_image = self.input_spikes / max(self.images, 1)
        return {
            "input_spikes_per_image": per_image,
            # dense-conv count: each input spike reaches K prototypes at <=25 offsets
            "approx_synaptic_events_per_image": per_image * width * PATCH * PATCH,
            "active_locations_fraction": self.active_locations / max(self.images, 1) / side**2,
            "active_units_per_active_location": self.active_units
            / max(self.active_locations, 1),
            "steps": steps,
        }


@torch.no_grad()
def encode(
    images: Tensor,
    weights: Tensor,
    *,
    winners: int,
    pools: Iterable[int] = (14,),
    steps: int = 8,
    decay: float = 0.8,
    gain: float = 2.0,
    seed: int = 0,
    batch: int = 256,
    device: str | torch.device = "cpu",
) -> tuple[dict[int, Tensor], EncodeStats]:
    """Return ``{pool_size: [N, K * (28 / pool)^2]}`` sum-pooled features (CPU)."""
    pools = tuple(pools)
    generator = torch.Generator(device=device).manual_seed(seed)
    weights = weights.to(device)
    out: dict[int, list[Tensor]] = {p: [] for p in pools}
    stats = EncodeStats()
    for chunk in images.split(batch):
        probability = onoff_probabilities(chunk.to(device), gain=gain)
        total = None
        for trace, spikes in spike_traces(
            probability, steps=steps, decay=decay, generator=generator
        ):
            activity = competitive_activity(trace, weights, winners)
            total = activity if total is None else total + activity
            stats.input_spikes += spikes
        total /= steps
        active = total > 0
        stats.images += len(chunk)
        stats.active_units += float(active.sum())
        stats.active_locations += float(active.any(1).sum())
        for p in pools:
            pooled = avg_pool2d(total, p, stride=p) * (p * p)
            out[p].append(pooled.flatten(1).cpu())
    return {p: torch.cat(v) for p, v in out.items()}, stats


def standardise(train: Tensor, *others: Tensor) -> list[Tensor]:
    """One-time affine standardisation with training-split statistics (disclosed)."""
    mean = train.mean(0)
    std = train.std(0)
    std = torch.where(std > 1e-6, std, torch.ones_like(std))
    return [(x - mean) / std for x in (train, *others)]


@torch.no_grad()
def nlms_readout(
    h: Tensor,
    labels: Tensor,
    *,
    epochs: int = 20,
    lr: float = 0.5,
    eps: float = 1.0,
    batch: int = 128,
    seed: int = 0,
    softmax: bool = False,
) -> Tensor:
    """Normalised delta rule: dW = lr * h (t - y) / (eps + ||h||^2), per sample.

    ``softmax=False`` (experiment-032 predeclared readout): ``y = h W``, i.e.
    normalised LMS on squared error.  ``softmax=True`` (032b iteration): ``y`` is
    the softmax of the ten output potentials, i.e. the output-local cross-entropy
    delta rule; the softmax is a divisive normalisation shared by the ten output
    cells (disclosed population operation).  The step size uses only the
    presynaptic activity of the updated synapses.  Supervised; not gradient-free.
    """
    if len(h) != len(labels) or labels.dtype != torch.int64:
        raise ValueError("one int64 label per example required")
    generator = torch.Generator().manual_seed(seed)
    weights = torch.zeros(h.shape[1], 10, dtype=h.dtype)
    targets = one_hot(labels, 10).to(h.dtype)
    for _ in range(epochs):
        for ids in torch.randperm(len(h), generator=generator).split(batch):
            pre = h[ids]
            output = pre @ weights
            if softmax:
                output = output.softmax(1)
            step = pre / (eps + (pre * pre).sum(1, keepdim=True))
            weights += lr * step.T @ (targets[ids] - output) / len(ids)
    if not torch.isfinite(weights).all():
        raise FloatingPointError("delta-rule readout produced non-finite weights")
    return weights
