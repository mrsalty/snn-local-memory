"""Minimal MNIST IDX download, parsing, and binary-image preparation."""

import gzip
import struct
import urllib.request
from pathlib import Path

import torch
from torch import Tensor

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


def download(root: Path) -> None:
    """Download the four canonical MNIST gzip files unless already present."""
    root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        destination = root / name
        if not destination.exists():
            urllib.request.urlretrieve(BASE_URL + name, destination)  # noqa: S310


def _read_images(path: Path) -> Tensor:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, columns = struct.unpack(">IIII", handle.read(16))
        if magic != 2051 or (rows, columns) != (28, 28):
            raise ValueError(f"invalid MNIST image file: {path}")
        raw = torch.frombuffer(bytearray(handle.read()), dtype=torch.uint8)
    if raw.numel() != count * rows * columns:
        raise ValueError(f"truncated MNIST image file: {path}")
    return raw.reshape(count, rows, columns).clone()


def _read_labels(path: Path) -> Tensor:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"invalid MNIST label file: {path}")
        raw = torch.frombuffer(bytearray(handle.read()), dtype=torch.uint8)
    if raw.numel() != count:
        raise ValueError(f"truncated MNIST label file: {path}")
    return raw.to(torch.int64).clone()


def load(root: Path, *, train: bool) -> tuple[Tensor, Tensor]:
    """Return canonical MNIST uint8 images and int64 labels."""
    prefix = "train" if train else "t10k"
    return _read_images(root / f"{prefix}-images-idx3-ubyte.gz"), _read_labels(
        root / f"{prefix}-labels-idx1-ubyte.gz"
    )


def binary_14x14(images: Tensor, *, threshold: float = 0.2) -> Tensor:
    """Max-pool MNIST images to binary 14×14 feature vectors."""
    if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != torch.uint8:
        raise ValueError("images must be uint8 [examples, 28, 28]")
    pooled = images.reshape(-1, 14, 2, 14, 2).amax(dim=(2, 4)).to(torch.float64) / 255.0
    return (pooled >= threshold).to(torch.float64).reshape(images.shape[0], -1)
