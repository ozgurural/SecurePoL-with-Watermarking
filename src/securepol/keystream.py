"""Random numbers that anyone with the same key works out again, in any version of any library."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from scipy import special


class KeyStream:
    """Random numbers that follow from a key. SHAKE-256 makes them the same on every machine and in every version."""

    def __init__(self, *parts: str) -> None:
        self.seed = json.dumps(parts).encode()

    def _words(self, purpose: str, count: int) -> np.ndarray:
        raw = hashlib.shake_256(self.seed + b"/" + purpose.encode()).digest(8 * count)
        return np.frombuffer(raw, dtype="<u8")

    def integers(self, purpose: str, high: int, shape) -> torch.Tensor:
        """Whole numbers from 0 up to, not including, `high`."""
        words = self._words(purpose, int(np.prod(shape))) % np.uint64(high)
        return torch.from_numpy(words.astype(np.int64).reshape(shape))

    def normal(self, purpose: str, shape) -> torch.Tensor:
        """Standard normal numbers."""
        uniform = ((self._words(purpose, int(np.prod(shape))) >> np.uint64(11)).astype(np.float64) + 0.5) / 2**53
        return torch.from_numpy(special.ndtri(uniform).astype(np.float32).reshape(shape))

    def choose(self, purpose: str, total: int, count: int) -> torch.Tensor:
        """`count` different whole numbers below `total`."""
        return torch.from_numpy(np.argsort(self._words(purpose, total), kind="stable")[:count].astype(np.int64))
