"""Summary statistics over a manifest, built with pandas."""

from __future__ import annotations

import logging
from typing import Iterable

import pandas as pd

from .manifest import Record

log = logging.getLogger("audiocurate.report")

_QUALITY_COLS = ["duration_sec", "rms_db", "peak_db", "clipping_ratio", "silence_ratio", "est_snr_db", "vad_ratio"]


def to_frame(records: Iterable[Record]) -> pd.DataFrame:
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
    df = to_frame(records)
    if df.empty:
        return {"n_files": 0, "total_hours": 0.0}
    summary = {
        "n_files": int(len(df)),
        "total_hours": round(float(df["duration_sec"].sum()) / 3600.0, 4),
        "sample_rates": {int(k): int(v) for k, v in df["sample_rate"].value_counts().items()},
    }
    present = [c for c in _QUALITY_COLS if c in df.columns]
    summary["quality_mean"] = {c: round(float(df[c].mean()), 4) for c in present}
    return summary


def render_text(summary: dict) -> str:
    lines = [
        f"files        : {summary.get('n_files', 0)}",
        f"total hours  : {summary.get('total_hours', 0.0)}",
    ]
    for col, val in summary.get("quality_mean", {}).items():
        lines.append(f"{col:<18} mean={val}")
    return "\n".join(lines)
