"""Deterministic train/dev/test splitting and sharding.

Two properties matter for reproducibility:

1. The split a record lands in must depend only on the record id and the
   seed -- never on iteration order, the number of workers, or the wall
   clock. We get this by hashing ``seed:id`` and mapping the hash into
   ``[0, 1)``. Re-running with the same seed reproduces the split even if
   new files were added in between (existing files keep their bucket).

2. Optional ``group_by`` (e.g. speaker id) keeps every record of a group
   in the same split, so a speaker never leaks across train/test.

Sharding then chunks each split into fixed-size shards, again in a stable
sorted order.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from .manifest import Record

log = logging.getLogger("audiocurate.split")


@dataclass
class SplitConfig:
    train: float = 0.9
    dev: float = 0.05
    test: float = 0.05
    seed: int = 1234
    shard_size: int = 1000
    group_by: Optional[str] = None  # meta key, e.g. "speaker"

    def normalised(self) -> tuple[float, float, float]:
        total = self.train + self.dev + self.test
        if total <= 0:
            raise ValueError("split fractions must sum to a positive number")
        return self.train / total, self.dev / total, self.test / total


def _unit_hash(key: str, seed: int) -> float:
    """Map ``key`` to a stable float in ``[0, 1)`` given ``seed``."""
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    # Use the first 8 bytes as a 64-bit int, scale to [0, 1).
    val = int.from_bytes(h[:8], "big")
    return val / float(1 << 64)


def _bucket(u: float, fr: tuple[float, float, float]) -> str:
    train, dev, _test = fr
    if u < train:
        return "train"
    if u < train + dev:
        return "dev"
    return "test"


def _group_key(rec: Record, group_by: Optional[str]) -> str:
    if group_by is None:
        return rec.id
    # Fall back to the record id if the group key is missing, so an
    # ungrouped record still splits deterministically rather than all
    # landing in one bucket.
    return str(rec.meta.get(group_by) or rec.id)


def split_records(records: Iterable[Record], cfg: SplitConfig) -> list[Record]:
    """Assign ``split`` and ``shard`` to every record, in place-ish.

    Returns a new list sorted by ``(split, id)`` with the fields filled
    in. Records are not mutated until assignment to keep the function
    safe to call on a shared list.
    """
    fr = cfg.normalised()
    recs = list(records)

    # Resolve the split per group first so grouped records stay together.
    group_split: dict[str, str] = {}
    for rec in recs:
        gk = _group_key(rec, cfg.group_by)
        if gk not in group_split:
            group_split[gk] = _bucket(_unit_hash(gk, cfg.seed), fr)

    for rec in recs:
        rec.split = group_split[_group_key(rec, cfg.group_by)]

    # Shard within each split, sorted by id for a stable layout.
    by_split: dict[str, list[Record]] = {"train": [], "dev": [], "test": []}
    for rec in recs:
        by_split.setdefault(rec.split, []).append(rec)

    out: list[Record] = []
    for split_name in ("train", "dev", "test"):
        bucket = sorted(by_split.get(split_name, []), key=lambda r: r.id)
        for i, rec in enumerate(bucket):
            rec.shard = i // max(1, cfg.shard_size)
        out.extend(bucket)

    counts = {k: len(v) for k, v in by_split.items()}
    log.info("split counts: %s (seed=%d)", counts, cfg.seed)
    return out


@dataclass
class SplitStats:
    counts: dict = field(default_factory=dict)
    shards: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"counts": self.counts, "shards": self.shards}


def split_stats(records: Iterable[Record]) -> SplitStats:
    counts: dict = {}
    shards: dict = {}
    for rec in records:
        s = rec.split or "unassigned"
        counts[s] = counts.get(s, 0) + 1
        if rec.shard is not None:
            shards.setdefault(s, set()).add(rec.shard)
    return SplitStats(counts=counts, shards={k: len(v) for k, v in shards.items()})
