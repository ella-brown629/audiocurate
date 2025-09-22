"""Threshold-based filtering driven by configuration.

A :class:`FilterConfig` is a flat bag of optional bounds. Each record is
checked against every configured bound; the first failing rule is
recorded as the reason it was dropped. ``None`` means "no constraint",
so a config only needs to specify the rules you care about.

The design goal is auditability: ``apply_filters`` returns both the kept
records and a per-drop reason table, so a run is explainable ("142 files
dropped for silence_ratio, 17 for clipping").
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .manifest import Record

log = logging.getLogger("audiocurate.filters")


@dataclass
class FilterConfig:
    """Inclusive bounds. A record must satisfy every set bound."""

    min_duration_sec: Optional[float] = None
    max_duration_sec: Optional[float] = None
    min_sample_rate: Optional[int] = None
    allowed_channels: Optional[list] = None
    max_clipping_ratio: Optional[float] = None
    min_rms_db: Optional[float] = None
    max_rms_db: Optional[float] = None
    max_silence_ratio: Optional[float] = None
    min_snr_db: Optional[float] = None
    min_vad_ratio: Optional[float] = None

    @classmethod
    def from_dict(cls, d: dict) -> "FilterConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(d) - known
        if unknown:
            # Not fatal -- warn so a typo'd key does not silently disable a rule.
            log.warning("ignoring unknown filter keys: %s", sorted(unknown))
        return cls(**{k: v for k, v in d.items() if k in known})


def _check(rec: Record, cfg: FilterConfig) -> Optional[str]:
    """Return the name of the first failed rule, or ``None`` if it passes."""
    q = rec.quality

    if cfg.min_duration_sec is not None and rec.duration_sec < cfg.min_duration_sec:
        return "min_duration_sec"
    if cfg.max_duration_sec is not None and rec.duration_sec > cfg.max_duration_sec:
        return "max_duration_sec"
    if cfg.min_sample_rate is not None and rec.sample_rate < cfg.min_sample_rate:
        return "min_sample_rate"
    if cfg.allowed_channels is not None and rec.channels not in cfg.allowed_channels:
        return "allowed_channels"

    if cfg.max_clipping_ratio is not None and q.get("clipping_ratio", 0.0) > cfg.max_clipping_ratio:
        return "max_clipping_ratio"
    if cfg.min_rms_db is not None and q.get("rms_db", -120.0) < cfg.min_rms_db:
        return "min_rms_db"
    if cfg.max_rms_db is not None and q.get("rms_db", -120.0) > cfg.max_rms_db:
        return "max_rms_db"
    if cfg.max_silence_ratio is not None and q.get("silence_ratio", 1.0) > cfg.max_silence_ratio:
        return "max_silence_ratio"
    if cfg.min_snr_db is not None and q.get("est_snr_db", 0.0) < cfg.min_snr_db:
        return "min_snr_db"
    if cfg.min_vad_ratio is not None and q.get("vad_ratio", 0.0) < cfg.min_vad_ratio:
        return "min_vad_ratio"
    return None


@dataclass
class FilterResult:
    kept: list = field(default_factory=list)
    dropped: list = field(default_factory=list)  # (record, reason)
    reasons: Counter = field(default_factory=Counter)

    @property
    def n_kept(self) -> int:
        return len(self.kept)

    @property
    def n_dropped(self) -> int:
        return len(self.dropped)

    def summary(self) -> dict:
        return {
            "kept": self.n_kept,
            "dropped": self.n_dropped,
            "by_reason": dict(self.reasons.most_common()),
        }


def apply_filters(records: Iterable[Record], cfg: FilterConfig) -> FilterResult:
    """Partition ``records`` into kept/dropped under ``cfg``."""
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
