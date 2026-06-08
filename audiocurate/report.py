"""Summary statistics over a manifest, built with pandas.

The report is intentionally human-first: a few aggregate numbers, a
per-split breakdown, and percentile tables for the quality signals so you
can sanity-check a corpus at a glance or paste it into a dataset card.
"""

from __future__ import annotations

import logging
from typing import Iterable

import pandas as pd

from .manifest import Record

log = logging.getLogger("audiocurate.report")

_QUALITY_COLS = ["duration_sec", "rms_db", "peak_db", "clipping_ratio", "silence_ratio", "est_snr_db", "vad_ratio"]
_PERCENTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def to_frame(records: Iterable[Record]) -> pd.DataFrame:
    """Flatten records into a tidy DataFrame, one row per file."""
    rows = []
    for r in records:
        row = {
            "id": r.id,
            "path": r.path,
            "duration_sec": r.duration_sec,
            "sample_rate": r.sample_rate,
            "channels": r.channels,
            "split": r.split or "unassigned",
        }
        row.update({k: r.quality.get(k) for k in r.quality})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(records: Iterable[Record]) -> dict:
    """Compute the full summary as a nested dict (JSON-friendly)."""
    df = to_frame(records)
    if df.empty:
        return {"n_files": 0, "total_hours": 0.0}

    summary: dict = {
        "n_files": int(len(df)),
        "total_hours": round(float(df["duration_sec"].sum()) / 3600.0, 4),
        "sample_rates": {int(k): int(v) for k, v in df["sample_rate"].value_counts().items()},
        "channels": {int(k): int(v) for k, v in df["channels"].value_counts().items()},
    }

    # Per-split file counts and hours.
    by_split = df.groupby("split")["duration_sec"].agg(["count", "sum"])
    summary["splits"] = {
        str(idx): {"files": int(r["count"]), "hours": round(float(r["sum"]) / 3600.0, 4)}
        for idx, r in by_split.iterrows()
    }

    # Percentile tables for whichever quality columns are present.
    present = [c for c in _QUALITY_COLS if c in df.columns]
    desc = df[present].describe(percentiles=_PERCENTILES)
    summary["quality"] = {
        col: {stat: _round(desc.loc[stat, col]) for stat in desc.index} for col in present
    }
    return summary


def _round(v) -> float:
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return v


def render_text(summary: dict) -> str:
    """Render the summary dict as a plain-text report."""
    lines = []
    lines.append(f"files        : {summary.get('n_files', 0)}")
    lines.append(f"total hours  : {summary.get('total_hours', 0.0)}")

    if summary.get("splits"):
        lines.append("")
        lines.append("split        files      hours")
        lines.append("-" * 34)
        for name, s in summary["splits"].items():
            lines.append(f"{name:<12} {s['files']:>6}   {s['hours']:>8.2f}")

    if summary.get("sample_rates"):
        sr = ", ".join(f"{k}Hz x{v}" for k, v in summary["sample_rates"].items())
        lines.append("")
        lines.append(f"sample rates : {sr}")

    if summary.get("quality"):
        lines.append("")
        lines.append("quality signal        p5       p50       p95")
        lines.append("-" * 46)
        for col, stats in summary["quality"].items():
            p5 = stats.get("5%", float("nan"))
            p50 = stats.get("50%", float("nan"))
            p95 = stats.get("95%", float("nan"))
            lines.append(f"{col:<18} {p5:>8.3f} {p50:>9.3f} {p95:>9.3f}")
    return "\n".join(lines)
