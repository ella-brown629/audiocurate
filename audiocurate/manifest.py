"""Manifest records and (de)serialisation.

A manifest is a flat list of :class:`Record` objects. On disk it is
either newline-delimited JSON (``.jsonl``) or a tab-separated table
(``.tsv``). JSONL is the canonical format -- it round-trips nested
quality signals losslessly; TSV is a convenience for spreadsheets and
flattens the quality block into columns.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator, Optional

log = logging.getLogger("audiocurate.manifest")

SCHEMA_VERSION = 2

# Columns emitted for TSV. JSONL keeps the full nested structure.
_TSV_COLUMNS = [
    "id",
    "path",
    "duration_sec",
    "sample_rate",
    "channels",
    "rms_db",
    "peak_db",
    "clipping_ratio",
    "silence_ratio",
    "est_snr_db",
    "vad_ratio",
    "content_hash",
    "split",
    "shard",
]


@dataclass
class Record:
    """One curated audio item.

    ``id`` defaults to the path; it stays stable through filtering and
    splitting so downstream joins keep working.
    """

    id: str
    path: str
    duration_sec: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    quality: dict = field(default_factory=dict)
    content_hash: str = ""
    fingerprint: str = ""
    split: Optional[str] = None
    shard: Optional[int] = None
    meta: dict = field(default_factory=dict)

    def flat(self) -> dict:
        """Flatten quality signals up to the top level for TSV output."""
        row = {
            "id": self.id,
            "path": self.path,
            "duration_sec": self.duration_sec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "content_hash": self.content_hash,
            "split": self.split if self.split is not None else "",
            "shard": self.shard if self.shard is not None else "",
        }
        for k in ("rms_db", "peak_db", "clipping_ratio", "silence_ratio", "est_snr_db", "vad_ratio"):
            row[k] = self.quality.get(k, "")
        return row

    @classmethod
    def from_json(cls, d: dict) -> "Record":
        return cls(
            id=d.get("id") or d["path"],
            path=d["path"],
            duration_sec=float(d.get("duration_sec", 0.0)),
            sample_rate=int(d.get("sample_rate", 0)),
            channels=int(d.get("channels", 0)),
            quality=d.get("quality", {}),
            content_hash=d.get("content_hash", ""),
            fingerprint=d.get("fingerprint", ""),
            split=d.get("split"),
            shard=d.get("shard"),
            meta=d.get("meta", {}),
        )


def _detect_format(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".tsv") or lower.endswith(".csv"):
        return "tsv"
    return "jsonl"


def write_manifest(path: str, records: Iterable[Record], fmt: Optional[str] = None) -> int:
    """Write records to ``path``. Returns the number written."""
    fmt = fmt or _detect_format(path)
    n = 0
    if fmt == "tsv":
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_TSV_COLUMNS, delimiter="\t")
            writer.writeheader()
            for r in records:
                writer.writerow(r.flat())
                n += 1
    else:
        with open(path, "w", encoding="utf-8") as fh:
            for r in records:
                d = asdict(r)
                d["_schema"] = SCHEMA_VERSION
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
                n += 1
    log.info("wrote %d records -> %s (%s)", n, path, fmt)
    return n


def read_manifest(path: str, fmt: Optional[str] = None) -> Iterator[Record]:
    """Stream records from ``path`` lazily.

    Yielding one record at a time keeps memory flat on large manifests;
    callers that need a list can wrap this in ``list(...)``.
    """
    fmt = fmt or _detect_format(path)
    if fmt == "tsv":
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                yield _record_from_tsv_row(row)
    else:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield Record.from_json(json.loads(line))


def _record_from_tsv_row(row: dict) -> Record:
    quality = {}
    for k in ("rms_db", "peak_db", "clipping_ratio", "silence_ratio", "est_snr_db", "vad_ratio"):
        v = row.get(k, "")
        if v != "":
            quality[k] = float(v)
    shard = row.get("shard", "")
    return Record(
        id=row.get("id") or row["path"],
        path=row["path"],
        duration_sec=float(row.get("duration_sec") or 0.0),
        sample_rate=int(row.get("sample_rate") or 0),
        channels=int(row.get("channels") or 0),
        quality=quality,
        content_hash=row.get("content_hash", ""),
        split=row.get("split") or None,
        shard=int(shard) if shard not in ("", None) else None,
    )


def load_records(path: str) -> list[Record]:
    """Convenience: read an entire manifest into a list."""
    return list(read_manifest(path))
