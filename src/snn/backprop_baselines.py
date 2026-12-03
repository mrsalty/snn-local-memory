"""Tuned backprop reference models for the experiment-032 protocol.

All models are trained end to end with labels.  They are references for the
local-learning stack, not local models.  Conv models read the deterministic
ON/OFF local-contrast-normalised firing probabilities of
``snn.conv_competitive.onoff_probabilities`` (analog input, no spike sampling).

Models
------
``mlp_512``     784 -> 512 ReLU -> 10 on raw pixels.
``cnn1``        ON/OFF -> conv 128 5x5 -> ReLU -> max-pool 7 (4x4 grid, 2048) -> linear.
``cnn2``        ON/OFF -> conv 128 5x5 -> ReLU -> max-pool 2 -> conv 256 3x3 -> ReLU
                -> max-pool 2 (7x7 grid, 12544) -> linear.
``cnn2_wta``    same shapes as ``cnn2`` but each conv is the local model's operation:
                unit-norm filters, cosine to the input patch, per-location top-k
                evidence (k-th minus (k+1)-th cosine), per-location unit norm; then
                2x2 average (sum/4) pooling as in the local stack.
"""

import torch
from torch import Tensor, nn
from torch.nn.functional import conv2d, normalize, relu

from snn.conv_competitive import onoff_probabilities

GAIN = 3.0  # experiment-032 retina gain


def onoff(images: Tensor) -> Tensor:
    """``[N, 28, 28]`` in [0, 1] -> ``[N, 2, 28, 28]`` ON/OFF probabilities."""
    return onoff_probabilities(images, gain=GAIN)


class CosineTopK(nn.Module):
    """Per-location cosine k-WTA conv layer (experiment-032 rule), differentiable.

    ``grad="hard"``: autograd through the hard top-k (exact almost-everywhere
    gradient; only the k+1 selected maps per location receive gradient).
    ``grad="st"``: forward is identical; backward uses a dense surrogate
    ``relu(cosine)`` (straight-through), so non-winning filters also learn.
    """

    def __init__(self, cin: int, cout: int, size: int, k: int, grad: str = "hard"):
        super().__init__()
        if not 1 <= k < cout or grad not in ("hard", "st"):
            raise ValueError("need 1 <= k < cout and grad in {hard, st}")
        self.k, self.grad, self.pad = k, grad, size // 2
        self.weight = nn.Parameter(torch.randn(cout, cin, size, size))
        self.register_buffer("ones", torch.ones(1, cin, size, size))

    def forward(self, x: Tensor) -> Tensor:
        w = normalize(self.weight.flatten(1), dim=1).view_as(self.weight)
        scores = conv2d(x, w, padding=self.pad)
        norm = conv2d(x * x, self.ones, padding=self.pad).clamp_min(0).add(1e-8).sqrt()
        cosine = scores / norm
        values, indices = cosine.topk(self.k + 1, dim=1)
        evidence = (values[:, : self.k] - values[:, self.k :]).clamp_min(0)
        hard = torch.zeros_like(cosine).scatter(1, indices[:, : self.k], evidence)
        if self.grad == "st":
            surrogate = relu(cosine)
            hard = hard.detach() + surrogate - surrogate.detach()
        return normalize(hard, dim=1, eps=1e-8)


class OnOff(nn.Module):
    def forward(self, x: Tensor) -> Tensor:  # x: [N, 28, 28]
        return onoff(x)


def mlp_512() -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 10))


def cnn1(width: int = 128) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(2, width, 5, padding=2), nn.ReLU(), nn.MaxPool2d(7),
        nn.Flatten(), nn.Linear(width * 16, 10),
    )


def cnn2(width1: int = 128, width2: int = 256) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(2, width1, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width1, width2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(width2 * 49, 10),
    )


def cnn2_wta(
    width1: int = 128, width2: int = 256, k1: int = 4, k2: int = 8, grad: str = "hard"
) -> nn.Module:
    return nn.Sequential(
        CosineTopK(2, width1, 5, k1, grad), nn.AvgPool2d(2),
        CosineTopK(width1, width2, 3, k2, grad), nn.AvgPool2d(2),
        nn.Flatten(), nn.Linear(width2 * 49, 10),
    )


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
