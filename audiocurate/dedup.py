"""Duplicate detection.

First cut: exact duplicates only, via a byte hash of decoded PCM. Near-
duplicate fingerprinting comes later.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .quality import to_mono

log = logging.getLogger("audiocurate.dedup")


def content_hash(samples: np.ndarray) -> str:
    """Exact SHA-1 over quantised mono PCM."""
    x = to_mono(samples)
    q = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    return hashlib.sha1(q.tobytes()).hexdigest()


@dataclass
class DupGroup:
    key: str
    members: list
    exact: bool

    @property
    def size(self) -> int:
        return len(self.members)


def group_exact(items: Iterable[tuple]) -> list:
    buckets = defaultdict(list)
    for rid, h in items:
        buckets[h].append(rid)
    groups = [DupGroup(key=h, members=m, exact=True) for h, m in buckets.items() if len(m) > 1]
    log.debug("found %d exact duplicate groups", len(groups))
    return groups


def select_survivors(groups: list) -> set:
    drop = set()
    for g in groups:
        drop.update(g.members[1:])
    return drop
