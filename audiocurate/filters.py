"""Threshold-based filtering driven by configuration."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .manifest import Record

log = logging.getLogger("audiocurate.filters")


@dataclass
class FilterConfig:
    min_duration_sec: Optional[float] = None
    max_duration_sec: Optional[float] = None
    min_sample_rate: Optional[int] = None
    max_clipping_ratio: Optional[float] = None
    min_rms_db: Optional[float] = None
    max_silence_ratio: Optional[float] = None

    @classmethod
    def from_dict(cls, d: dict) -> "FilterConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


def _check(rec: Record, cfg: FilterConfig) -> Optional[str]:
    q = rec.quality
    if cfg.min_duration_sec is not None and rec.duration_sec < cfg.min_duration_sec:
        return "min_duration_sec"
    if cfg.max_duration_sec is not None and rec.duration_sec > cfg.max_duration_sec:
        return "max_duration_sec"
    if cfg.min_sample_rate is not None and rec.sample_rate < cfg.min_sample_rate:
        return "min_sample_rate"
    if cfg.max_clipping_ratio is not None and q.get("clipping_ratio", 0.0) > cfg.max_clipping_ratio:
        return "max_clipping_ratio"
    if cfg.min_rms_db is not None and q.get("rms_db", -120.0) < cfg.min_rms_db:
        return "min_rms_db"
    if cfg.max_silence_ratio is not None and q.get("silence_ratio", 1.0) > cfg.max_silence_ratio:
        return "max_silence_ratio"
    return None


@dataclass
class FilterResult:
    kept: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    reasons: Counter = field(default_factory=Counter)

    @property
    def n_kept(self) -> int:
        return len(self.kept)

    @property
    def n_dropped(self) -> int:
        return len(self.dropped)

    def summary(self) -> dict:
        return {"kept": self.n_kept, "dropped": self.n_dropped, "by_reason": dict(self.reasons.most_common())}


def apply_filters(records: Iterable[Record], cfg: FilterConfig) -> FilterResult:
    result = FilterResult()
    for rec in records:
        reason = _check(rec, cfg)
        if reason is None:
            result.kept.append(rec)
        else:
            result.dropped.append((rec, reason))
            result.reasons[reason] += 1
    log.info("filter: kept=%d dropped=%d", result.n_kept, result.n_dropped)
    return result
