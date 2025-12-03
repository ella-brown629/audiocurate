"""Directory scan: walk a tree, probe each file, compute quality.

This is the expensive stage. It streams: each file is probed, optionally
decoded for quality + fingerprint, turned into a :class:`Record`, and
handed to a callback. Nothing is held in memory beyond the current file,
so a scan over a huge corpus stays flat.

Quality analysis decodes audio, which is slow, so it is opt-in
(``with_quality``) and bounded by ``probe_seconds`` -- we only need a
window to estimate loudness/SNR/silence, not the whole file.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

from . import dedup
from .manifest import Record
from .probe import iter_audio_files, load_samples, probe_file
from .quality import analyze

log = logging.getLogger("audiocurate.scan")


@dataclass
class ScanOptions:
    with_quality: bool = True
    with_fingerprint: bool = True
    probe_seconds: Optional[float] = 30.0
    skip_errors: bool = True


def scan_file(path: str, opts: ScanOptions) -> Optional[Record]:
    """Probe and analyze one file into a Record (or None on hard error)."""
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

    if opts.with_quality or opts.with_fingerprint:
        try:
            samples, sr = load_samples(path, max_seconds=opts.probe_seconds)
        except Exception as exc:  # noqa: BLE001
            log.warning("decode failed for %s: %s", path, exc)
            if not opts.skip_errors:
                raise
            return rec  # header-only record; quality stays empty
        if opts.with_quality:
            rec.quality = analyze(samples, sr).as_dict()
        if opts.with_fingerprint:
            rec.content_hash = dedup.content_hash(samples)
            rec.fingerprint = dedup.fingerprint(samples, sr)

    return rec


def scan_tree(
    root: str,
    opts: Optional[ScanOptions] = None,
    on_progress: Optional[Callable[[int], None]] = None,
) -> Iterator[Record]:
    """Yield a Record per audio file under ``root``."""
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
