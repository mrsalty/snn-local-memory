"""Shared CIFAR-10 loader, split and ON/OFF preprocessing for the team ladders.

Self-contained (only torch + numpy + stdlib); copy this file as-is into another
worktree's ``src/snn/`` to get identical data handling.

Spec (team CIFAR-10 ladders, 2026-12-03)
---------------------------------------
* Data: ``cifar-10-batches-py`` (torchvision CIFAR10 format) under ``root``.
* Split: of the 50k official training images, the LAST 500 images of each class
  (in file order data_batch_1..5) form the validation set (5k); the other 45k are
  the training set.  The official 10k test set is used only for frozen confirms.
* No data augmentation anywhere.
* Input: per-image, per-colour-channel local contrast normalisation (LCN, 5x5
  neighbourhood, zero padding, eps = 10/255): z = (x - mean5x5) / (||x - mean||_5x5 + eps);
  then ON = clip(gain*z, 0, 1), OFF = clip(-gain*z, 0, 1), gain = 3.0.
  Output: 6 channels [R_on, G_on, B_on, R_off, G_off, B_off] of firing
  probabilities in [0, 1], 32x32.
* ``if_rate`` is the deterministic integrate-and-fire (sigma-delta) coder:
  v0 = 0.5; each step v += p; spike if v >= 1; v -= spike.  ``if_rate`` returns
  (spike count / T, spike count).
"""

import pickle
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import avg_pool2d

DEFAULT_ROOT = Path("data/cifar-10")
GAIN = 3.0
EPS = 10 / 255
LCN_SIZE = 5
VAL_PER_CLASS = 500
CLASSES = 10


def _read_batch(path: Path) -> tuple[Tensor, Tensor]:
    with open(path, "rb") as handle:
        entry = pickle.load(handle, encoding="latin1")  # noqa: S301 (official CIFAR format)
    data = np.asarray(entry["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    labels = np.asarray(entry["labels"], dtype=np.int64)
    return torch.from_numpy(data.copy()), torch.from_numpy(labels.copy())


def load_raw(root: Path | str = DEFAULT_ROOT, *, train: bool) -> tuple[Tensor, Tensor]:
    """Return uint8 images ``[N, 3, 32, 32]`` and int64 labels ``[N]``."""
    base = Path(root) / "cifar-10-batches-py"
    names = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
    parts = [_read_batch(base / n) for n in names]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def split_indices(labels: Tensor) -> tuple[Tensor, Tensor]:
    """Train / validation indices: last ``VAL_PER_CLASS`` of each class -> validation."""
    val = torch.cat([torch.where(labels == c)[0][-VAL_PER_CLASS:] for c in range(CLASSES)])
    mask = torch.ones(len(labels), dtype=torch.bool)
    mask[val] = False
    return torch.where(mask)[0], val.sort().values


def load_split(root: Path | str = DEFAULT_ROOT) -> dict[str, tuple[Tensor, Tensor]]:
    """``{"train": (x, y), "val": (x, y), "test": (x, y)}`` with uint8 images."""
    x, y = load_raw(root, train=True)
    tr, va = split_indices(y)
    xt, yt = load_raw(root, train=False)
    return {"train": (x[tr], y[tr]), "val": (x[va], y[va]), "test": (xt, yt)}


def onoff(images: Tensor, *, gain: float = GAIN, eps: float = EPS) -> Tensor:
    """uint8 or [0,1] float ``[B, 3, 32, 32]`` -> ON/OFF probabilities ``[B, 6, 32, 32]``."""
    x = images.float() / 255 if images.dtype == torch.uint8 else images.float()
    pad = LCN_SIZE // 2
    n = LCN_SIZE * LCN_SIZE
    mean = avg_pool2d(x, LCN_SIZE, stride=1, padding=pad, count_include_pad=True)
    square = avg_pool2d(x * x, LCN_SIZE, stride=1, padding=pad, count_include_pad=True)
    norm = (n * (square - mean * mean)).clamp_min(0).sqrt()
    z = (x - mean) / (norm + eps)
    return torch.cat([(gain * z).clamp(0, 1), (-gain * z).clamp(0, 1)], dim=1)


def if_rate(p: Tensor, steps: int = 4) -> tuple[Tensor, Tensor]:
    """Deterministic IF coding of rates ``p`` in [0, 1] over ``steps`` steps.

    Returns ``(count / steps, count)``.  With constant drive this equals
    ``floor(0.5 + steps * p)`` up to float rounding; the loop is the actual neuron.
    """
    v = torch.full_like(p, 0.5)
    count = torch.zeros_like(p)
    for _ in range(steps):
        v = v + p
        s = (v >= 1).to(p.dtype)
        v = v - s
        count = count + s
    return count / steps, count
