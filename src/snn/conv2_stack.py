"""Team conv2 stack: a second winner-only conv-competitive layer on frozen layer-1 codes.

Layer 1 is the experiment-032 model (``snn.conv_competitive``), frozen.  At every
time step its per-location k-WTA activity ``a1(t)`` (``[B, K1, 28, 28]``) is 2x2
sum-pooled to ``u(t)`` (``[B, K1, 14, 14]``) and integrated in a layer-2 trace
``s(t) = decay * s(t-1) + u(t)``.  Layer 2 learns K2 unit-norm ``K1 x 3 x 3``
prototypes from patches of the step-averaged trace with the same winner-only instar
rule as layer 1, and encodes with the same per-location top-k rule, averaged over
steps and sum-pooled to a G x G grid.

``u(t)`` is graded k-WTA evidence, not emitted spikes; top-k and per-location
normalisation are disclosed centralised operations (as in 032).
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn.functional import avg_pool2d, normalize, unfold

from snn.conv_competitive import competitive_activity, onoff_probabilities, spike_traces

PATCH2 = 3
PRE_POOL = 2


def sum_pool_grid(maps: Tensor, grid: int) -> Tensor:
    """Sum-pool ``[B, K, H, W]`` onto a ``grid x grid`` lattice -> ``[B, K * grid^2]``."""
    side = maps.shape[-1]
    # PyTorch adaptive-pool bins [floor(i*S/G), ceil((i+1)*S/G)); overlap if S % G != 0.
    bounds = [(i * side // grid, -(-(i + 1) * side // grid)) for i in range(grid)]
    rows = torch.stack([maps[:, :, a:b].sum(2) for a, b in bounds], 2)  # [B, K, G, W]
    cells = torch.stack([rows[..., a:b].sum(3) for a, b in bounds], 3)  # [B, K, G, G]
    return cells.flatten(1)


def stack_steps(
    images: Tensor,
    w1: Tensor,
    *,
    k1: int,
    steps: int,
    decay: float,
    gain: float,
    generator: torch.Generator | None,
    analog: bool = False,
) -> Iterator[tuple[Tensor, Tensor, Tensor, float]]:
    """Yield ``(a1(t), u(t), s(t), input_spikes)`` for each time step."""
    probability = onoff_probabilities(images, gain=gain)
    trace2 = None
    for trace, spikes in spike_traces(
        probability, steps=steps, decay=decay, generator=generator, analog=analog
    ):
        a1 = competitive_activity(trace, w1, k1)
        u = avg_pool2d(a1, PRE_POOL) * PRE_POOL**2
        trace2 = u.clone() if trace2 is None else trace2.mul_(decay).add_(u)
        yield a1, u, trace2, spikes


def mean_layer2_trace(images, w1, **kwargs) -> Tensor:
    total = None
    count = 0
    for _, _, s, _ in stack_steps(images, w1, **kwargs):
        total = s.clone() if total is None else total + s
        count += 1
    return total / count


@torch.no_grad()
def learn_layer2(
    images: Tensor,
    w1: Tensor,
    *,
    width: int,
    k1: int = 4,
    passes: int = 2,
    images_per_pass: int = 20_000,
    patches_per_image: int = 50,
    batch: int = 1000,
    chunk: int = 250,
    lr: float = 0.2,
    steps: int = 8,
    decay: float = 0.8,
    gain: float = 3.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    analog: bool = False,
) -> tuple[Tensor, dict]:
    """Learn ``[K2, K1, 3, 3]`` unit-norm prototypes with the winner-only instar rule.

    ``passes=0`` returns the sampled-patch initialisation (the sampled control).
    """
    cpu = torch.Generator().manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    w1 = w1.to(device)
    common = dict(k1=k1, steps=steps, decay=decay, gain=gain, generator=gen, analog=analog)

    def draw(count: int) -> Iterator[Tensor]:
        ids = torch.randint(len(images), (count,), generator=cpu)
        for part in ids.split(chunk):
            s = mean_layer2_trace(images[part].to(device), w1, **common)
            columns = unfold(s, PATCH2, padding=PATCH2 // 2)  # [B, K1*9, L]
            b, _, locations = columns.shape
            where = torch.randint(locations, (b, patches_per_image), generator=cpu)
            rows = torch.arange(b)[:, None].expand_as(where)
            patches = columns.permute(0, 2, 1)[rows.to(device), where.to(device)]
            patches = patches.reshape(-1, columns.shape[1])
            yield patches[patches.norm(dim=1) > 0]

    initial = []
    have = 0
    while have < width:
        for patches in draw(max(1, -(-4 * width // patches_per_image))):
            initial.append(patches)
            have += len(patches)
    initial = torch.cat(initial)
    pick = torch.randperm(len(initial), generator=cpu)[:width].to(device)
    weights = normalize(initial[pick], dim=1)
    wins = torch.zeros(width, device=device)
    seen = 0
    for _ in range(passes):
        for patches in draw(images_per_pass):
            patches = normalize(patches, dim=1)
            order = torch.randperm(len(patches), generator=cpu).to(device)
            for ids in order.split(batch):
                sample = patches[ids]
                seen += len(sample)
                winners = (sample @ weights.T).argmax(1)
                totals = torch.zeros_like(weights).index_add_(0, winners, sample)
                counts = torch.bincount(winners, minlength=width).to(weights.dtype)
                wins += counts
                active = counts > 0
                weights[active] += lr * (
                    totals[active] / counts[active, None] - weights[active]
                )
                weights = normalize(weights, dim=1)
    stats = {
        "nonempty_patches_used": seen,
        "never_won": int((wins == 0).sum()) if passes else None,
        "max_win_share": float(wins.max() / wins.sum().clamp_min(1)) if passes else None,
        "win_histogram": torch.sort(wins, descending=True).values.cpu().tolist()
        if passes
        else None,
    }
    channels = w1.shape[0]
    return weights.reshape(width, channels, PATCH2, PATCH2).cpu(), stats


def random_layer2(width: int, channels: int, *, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    weights = normalize(torch.randn(width, channels * PATCH2 * PATCH2, generator=generator), dim=1)
    return weights.reshape(width, channels, PATCH2, PATCH2)


@dataclass
class StackStats:
    images: int = 0
    input_spikes: float = 0.0
    l1_active_units: float = 0.0
    l1_active_locations: float = 0.0
    l2_input_nonzero: float = 0.0  # summed over steps
    l2: dict = field(default_factory=dict)  # key -> {active_units, active_locations, usage}

    def summary(self, k1_width: int) -> dict:
        n = max(self.images, 1)
        out = {
            "input_spikes_per_image": self.input_spikes / n,
            "l1_approx_events_per_image": self.input_spikes / n * k1_width * 25,
            "l1_active_locations_fraction": self.l1_active_locations / n / 28**2,
            "l1_active_units_per_active_location": self.l1_active_units
            / max(self.l1_active_locations, 1),
            "l2_input_nonzero_per_image_summed_over_steps": self.l2_input_nonzero / n,
        }
        for key, d in self.l2.items():
            usage = d["usage"]
            width = len(usage)
            out[f"l2_{key[0]}_k{key[1]}"] = {
                "approx_events_per_image": self.l2_input_nonzero / n * width * PATCH2**2,
                "active_locations_fraction": d["active_locations"] / n / 14**2,
                "active_units_per_active_location": d["active_units"]
                / max(d["active_locations"], 1),
                "never_active_prototypes": int((usage == 0).sum()),
                "max_usage_share": float(usage.max() / usage.sum().clamp_min(1)),
                "usage_sorted": torch.sort(usage, descending=True).values.tolist(),
            }
        return out


@torch.no_grad()
def encode_stack(
    images: Tensor,
    w1: Tensor,
    layer2: Mapping[str, Tensor],
    *,
    k1: int,
    k2s: tuple[int, ...],
    grids: tuple[int, ...],
    l1_pool: int = 7,
    steps: int = 8,
    decay: float = 0.8,
    gain: float = 3.0,
    seed: int = 0,
    batch: int = 250,
    device: str | torch.device = "cpu",
    analog: bool = False,
    dtype: torch.dtype = torch.float16,
) -> tuple[Tensor, dict[tuple[str, int, int], Tensor], StackStats]:
    """Return layer-1 features ``[N, K1 * (28/l1_pool)^2]`` and layer-2 features.

    Layer-2 features are keyed ``(name, k2, grid)`` -> ``[N, K2 * grid^2]``.  All
    layer-2 variants see the same layer-1 activity (paired comparison).
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    w1 = w1.to(device)
    layer2 = {name: w.to(device) for name, w in layer2.items()}
    l1_out: list[Tensor] = []
    l2_out: dict[tuple[str, int, int], list[Tensor]] = {
        (name, k2, g): [] for name in layer2 for k2 in k2s for g in grids
    }
    stats = StackStats()
    for name, w in layer2.items():
        for k2 in k2s:
            stats.l2[(name, k2)] = {
                "active_units": 0.0,
                "active_locations": 0.0,
                "usage": torch.zeros(len(w), dtype=torch.float64),
            }
    for chunk in images.split(batch):
        l1_total = None
        l2_total: dict[tuple[str, int], Tensor] = {}
        for a1, u, s, spikes in stack_steps(
            chunk.to(device), w1, k1=k1, steps=steps, decay=decay, gain=gain,
            generator=generator, analog=analog,
        ):
            stats.input_spikes += spikes
            stats.l2_input_nonzero += float((u > 0).sum())
            l1_total = a1 if l1_total is None else l1_total + a1
            for name, w in layer2.items():
                for k2 in k2s:
                    a2 = competitive_activity(s, w, k2)
                    key = (name, k2)
                    l2_total[key] = a2 if key not in l2_total else l2_total[key] + a2
        l1_total /= steps
        active = l1_total > 0
        stats.images += len(chunk)
        stats.l1_active_units += float(active.sum())
        stats.l1_active_locations += float(active.any(1).sum())
        pooled = avg_pool2d(l1_total, l1_pool) * l1_pool**2
        l1_out.append(pooled.flatten(1).cpu().to(dtype))
        for (name, k2), total in l2_total.items():
            total /= steps
            active = total > 0
            d = stats.l2[(name, k2)]
            d["active_units"] += float(active.sum())
            d["active_locations"] += float(active.any(1).sum())
            d["usage"] += active.sum((0, 2, 3)).cpu().to(torch.float64)
            for g in grids:
                l2_out[(name, k2, g)].append(sum_pool_grid(total, g).cpu().to(dtype))
    return (
        torch.cat(l1_out),
        {key: torch.cat(v) for key, v in l2_out.items()},
        stats,
    )
