"""Manifest records and JSONL (de)serialisation.

A manifest is a flat list of :class:`Record` objects, stored as
newline-delimited JSON. (TSV output comes later.)
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator, Optional

log = logging.getLogger("audiocurate.manifest")

SCHEMA_VERSION = 2


@dataclass
class Record:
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


def write_manifest(path: str, records: Iterable[Record], fmt: Optional[str] = None) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            d = asdict(r)
            d["_schema"] = SCHEMA_VERSION
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    log.info("wrote %d records -> %s", n, path)
    return n


def read_manifest(path: str, fmt: Optional[str] = None) -> Iterator[Record]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield Record.from_json(json.loads(line))


def load_records(path: str) -> list[Record]:
    return list(read_manifest(path))
