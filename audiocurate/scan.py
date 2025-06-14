"""Directory scan: walk a tree, probe each file, compute quality."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

from .manifest import Record
from .probe import iter_audio_files, load_samples, probe_file
from .quality import analyze

log = logging.getLogger("audiocurate.scan")


@dataclass
class ScanOptions:
    with_quality: bool = True
    probe_seconds: Optional[float] = 30.0
    skip_errors: bool = True


def scan_file(path: str, opts: ScanOptions) -> Optional[Record]:
    info = probe_file(path)
    if not info.ok:
        if opts.skip_errors:
            log.warning("skipping unreadable file: %s (%s)", path, info.error)
            return None
        raise IOError(f"cannot read {path}: {info.error}")

    rec = Record(
        id=path,
        path=path,
        duration_sec=info.duration_sec,
        sample_rate=info.sample_rate,
        channels=info.channels,
        meta={"subtype": info.subtype, "bytes": info.bytes},
    )

    if opts.with_quality:
        try:
            samples, sr = load_samples(path, max_seconds=opts.probe_seconds)
        except Exception as exc:  # noqa: BLE001
            log.warning("decode failed for %s: %s", path, exc)
            if not opts.skip_errors:
                raise
            return rec
        rec.quality = analyze(samples, sr).as_dict()
    return rec


def scan_tree(
    root: str,
    opts: Optional[ScanOptions] = None,
    on_progress: Optional[Callable[[int], None]] = None,
) -> Iterator[Record]:
    opts = opts or ScanOptions()
    seen = 0
    for path in iter_audio_files(root):
        rec = scan_file(path, opts)
        seen += 1
        if on_progress is not None:
            on_progress(seen)
        if rec is not None:
            yield rec
    log.info("scanned %d files under %s", seen, root)
