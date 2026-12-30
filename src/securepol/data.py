"""Data sets, held in memory and used without augmentation, so that a replay sees the same inputs.

Images are arrays of pixels with one label each. Text is an array of tokens (int64) with a label per position: the
token that follows.
"""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .keystream import KeyStream

BUILT_IN = ("CIFAR10", "CIFAR100", "MNIST", "FashionMNIST", "KMNIST")

# Mean and standard deviation per channel. Other data sets are measured on their own training split.
STATISTICS = {
    "CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "CIFAR100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "MNIST": ((0.5,), (0.5,)),
    "FashionMNIST": ((0.5,), (0.5,)),
}


@dataclass(frozen=True)
class Layout:
    """What a network and a watermark need to know about the data: the number of classes and the shape of one input."""

    classes: int
    shape: tuple
    tokens: bool = False


@dataclass
class Examples:
    """Inputs, labels, the number of classes, and the statistics that normalise images."""

    x: torch.Tensor
    y: torch.Tensor
    classes: int
    mean: tuple = (0.0,)
    std: tuple = (1.0,)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def layout(self) -> Layout:
        return Layout(self.classes, tuple(self.x.shape[1:]), self.x.dtype == torch.int64)

    def batch(self, index, device="cpu"):
        index = torch.as_tensor(np.asarray(index, dtype=np.int64))
        if self.x.dtype == torch.int64:
            return self.x[index].to(device), self.y[index].to(device)
        x = self.x[index].float()
        if self.x.dtype == torch.uint8:
            x = x / 255
        view = (1, -1) + (1,) * (x.ndim - 2)
        x = (x - torch.tensor(self.mean).view(view)) / torch.tensor(self.std).view(view)
        return x.to(device), self.y[index].to(device)

    def digests(self) -> np.ndarray:
        """SHA-256 of every example, input and label together (N x 32 bytes)."""
        x, y = self.x.contiguous().numpy(), self.y.contiguous().numpy()
        joined = b"".join(hashlib.sha256(x[i].tobytes() + y[i].tobytes()).digest() for i in range(len(y)))
        return np.frombuffer(joined, dtype=np.uint8).reshape(len(y), 32)


def load_data(name: str, root: str = "data", args: dict | None = None) -> tuple[Examples, Examples]:
    """Return the training and test split of a built-in data set, or of "package.module:function"."""
    args = dict(args or {})
    if name in MADE_UP:
        return MADE_UP[name](**args)
    if name == "text":
        return text(root, **args)
    if ":" in name:
        module, _, function = name.partition(":")
        return getattr(importlib.import_module(module), function)(root=root, **args)
    if name not in BUILT_IN:
        known = ", ".join([*MADE_UP, "text", *BUILT_IN])
        raise ValueError(f"Unknown data set '{name}'. Use {known}, or 'package.module:function'.")
    import torchvision

    splits = []
    for train in (True, False):
        source = getattr(torchvision.datasets, name)(root=root, train=train, download=True, **args)
        x = torch.as_tensor(np.asarray(source.data))
        x = x[:, None] if x.ndim == 3 else x.permute(0, 3, 1, 2)
        splits.append((x.contiguous(), torch.as_tensor(np.asarray(source.targets), dtype=torch.int64)))
    mean, std = STATISTICS.get(name) or _measure(splits[0][0])
    classes = int(splits[0][1].max()) + 1
    return tuple(Examples(x, y, classes, mean, std) for x, y in splits)


def synthetic(examples: int = 2048, classes: int = 4, shape=(3, 16, 16), noise: float = 2.0, seed: int = 0):
    """A small made-up task that needs no download: every class is a fixed random pattern under noise."""
    rng = np.random.default_rng(seed)
    patterns = rng.standard_normal((classes, *shape), dtype=np.float32)
    splits = []
    for size in (examples, max(classes, examples // 4)):
        y = rng.integers(0, classes, size)
        x = patterns[y] + noise * rng.standard_normal((size, *shape), dtype=np.float32)
        splits.append(Examples(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)), classes))
    return tuple(splits)


def sums(examples: int = 2048, length: int = 48, seed: int = 0):
    """A small made-up language that needs no download: lines of sums such as 07+35=42."""
    rng = np.random.default_rng(seed)
    terms = rng.integers(0, 50, (2, (examples + examples // 4) * (length // 9 + 2)))
    return _windows("".join(f"{a:02d}+{b:02d}={a + b:02d} " for a, b in terms.T).encode(), length, examples)


def text(root: str, file: str, length: int = 128, holdout: float = 0.1):
    """Your own text file under `root`, read byte by byte; the last part is held out for testing."""
    raw = (Path(root) / file).read_bytes()
    count = (len(raw) - 1) // length
    if count < 2:
        raise ValueError(f"{file} is too short for windows of {length} bytes.")
    return _windows(raw, length, count - max(1, int(count * holdout)))


def _windows(raw: bytes, length: int, training: int):
    stream = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    count = (len(stream) - 1) // length
    x = torch.from_numpy(stream[: count * length].reshape(count, length))
    y = torch.from_numpy(stream[1 : count * length + 1].reshape(count, length))
    return Examples(x[:training], y[:training], 256), Examples(x[training:], y[training:], 256)


MADE_UP = {"synthetic": synthetic, "sums": sums}


def order_of_examples(size: int, batch_size: int, epochs: int, seed: int, reshuffle: bool) -> np.ndarray:
    """Which example is used when: one row per epoch, or a single row that every epoch repeats.

    The order follows from the seed, so a forger cannot choose one that steers the training.
    """
    steps = size // batch_size
    if steps == 0:
        raise ValueError(f"A batch of {batch_size} is larger than the training split ({size} examples).")
    stream = KeyStream("securepol", "order", str(seed))
    rows = [stream.choose(f"epoch {epoch}", size, steps * batch_size) for epoch in range(epochs if reshuffle else 1)]
    return torch.stack(rows).numpy()


def interval_hash(digests: np.ndarray, order: np.ndarray, batch_size: int, start: int, stop: int) -> str:
    """SHA-256 over the examples used from step `start` up to step `stop`, in the order of use."""
    steps = order.shape[1] // batch_size
    total = hashlib.sha256()
    for step in range(start, stop):
        total.update(digests[batch_indices(order, batch_size, steps, step)].tobytes())
    return total.hexdigest()


def batch_indices(order: np.ndarray, batch_size: int, steps_per_epoch: int, step: int) -> np.ndarray:
    epoch, position = divmod(step, steps_per_epoch)
    row = order[epoch % len(order)]
    return row[position * batch_size : (position + 1) * batch_size]


def _measure(x: torch.Tensor) -> tuple[tuple, tuple]:
    dims = (0, *range(2, x.ndim))
    x = x.double() / 255 if x.dtype == torch.uint8 else x.double()
    return tuple(x.mean(dims).tolist()), tuple(x.std(dims).clamp_min(1e-8).tolist())
