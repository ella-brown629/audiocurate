"""Deterministic train/dev/test splitting.

Scaffold: seeded hashing + bucket boundaries. Assignment comes next.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Iterable

from .manifest import Record

log = logging.getLogger("audiocurate.split")


@dataclass
class SplitConfig:
    train: float = 0.9
    dev: float = 0.05
    test: float = 0.05
    seed: int = 1234
    shard_size: int = 1000

    def normalised(self) -> tuple[float, float, float]:
        total = self.train + self.dev + self.test
        if total <= 0:
            raise ValueError("split fractions must sum to a positive number")
        return self.train / total, self.dev / total, self.test / total


def _unit_hash(key: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def _bucket(u: float, fr: tuple[float, float, float]) -> str:
    train, dev, _test = fr
    if u < train:
        return "train"
    if u < train + dev:
        return "dev"
    return "test"


