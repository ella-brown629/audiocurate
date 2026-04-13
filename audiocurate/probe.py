"""Read audio headers and basic metadata.

We deliberately keep two loading paths:

* ``soundfile`` for the common WAV/FLAC/OGG cases. It reads the header
  without decoding the whole file, which matters when you are walking a
  multi-terabyte corpus.
* an optional ``torchaudio`` fallback for container formats libsndfile
  does not understand (mp3/m4a on some builds). It is only imported when
  needed so the dependency stays optional.

``probe_file`` returns an :class:`AudioInfo`. It never raises for a bad
file -- a corrupt or unreadable entry comes back with ``ok=False`` and an
``error`` string so the scanner can record it instead of crashing the
whole walk.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

log = logging.getLogger("audiocurate.probe")

# Extensions we are willing to look at. Anything else is skipped by the
# directory walker before we ever get here.
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a", ".aac"}

# Formats libsndfile typically cannot open on a default build; for these
# we go straight to the torchaudio path.
_TORCHAUDIO_FIRST = {".mp3", ".m4a", ".aac"}


@dataclass
class AudioInfo:
    """Header-level facts about one audio file."""

    path: str
    ok: bool = True
    error: Optional[str] = None
    sample_rate: int = 0
    channels: int = 0
    frames: int = 0
    duration_sec: float = 0.0
    subtype: str = ""
    bytes: int = 0
    ext: str = ""
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {
            "path": self.path,
            "ok": self.ok,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frames": self.frames,
            "duration_sec": round(self.duration_sec, 4),
            "subtype": self.subtype,
            "bytes": self.bytes,
            "ext": self.ext,
        }
        if self.error:
            d["error"] = self.error
        return d


def _probe_soundfile(path: str) -> AudioInfo:
    import soundfile as sf

    info = sf.info(path)
    frames = int(info.frames)
    sr = int(info.samplerate)
    duration = frames / sr if sr else 0.0
    return AudioInfo(
        path=path,
        ok=True,
        sample_rate=sr,
        channels=int(info.channels),
        frames=frames,
        duration_sec=duration,
        subtype=str(info.subtype or ""),
        bytes=os.path.getsize(path),
        ext=os.path.splitext(path)[1].lower(),
    )


def _probe_torchaudio(path: str) -> AudioInfo:
    import torchaudio  # optional, imported lazily

    meta = torchaudio.info(path)
    sr = int(meta.sample_rate)
    frames = int(meta.num_frames)
    duration = frames / sr if sr else 0.0
    return AudioInfo(
        path=path,
        ok=True,
        sample_rate=sr,
        channels=int(meta.num_channels),
        frames=frames,
        duration_sec=duration,
        subtype=str(getattr(meta, "encoding", "") or ""),
        bytes=os.path.getsize(path),
        ext=os.path.splitext(path)[1].lower(),
    )


def probe_file(path: str) -> AudioInfo:
    """Probe a single file, never raising for bad input."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in _TORCHAUDIO_FIRST:
            try:
                return _probe_torchaudio(path)
            except Exception:  # noqa: BLE001 - fall back to soundfile
                return _probe_soundfile(path)
        return _probe_soundfile(path)
    except Exception as exc:  # noqa: BLE001 - report, do not crash the walk
        log.debug("probe failed for %s: %s", path, exc)
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        return AudioInfo(path=path, ok=False, error=str(exc), ext=ext, bytes=size)


def load_samples(path: str, max_seconds: Optional[float] = None) -> tuple[np.ndarray, int]:
    """Decode (a prefix of) a file to a float32 mono-or-multichannel array.

    Returns ``(samples, sample_rate)`` where ``samples`` is shaped
    ``(channels, n)``. We only decode up to ``max_seconds`` because the
    quality probes operate on a window, not the whole file.
    """
    import soundfile as sf

    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = f.frames if max_seconds is None else min(f.frames, int(max_seconds * sr))
        data = f.read(frames=n, dtype="float32", always_2d=True)
    # soundfile gives (n, channels); transpose to (channels, n) for DSP.
    return np.ascontiguousarray(data.T), sr


def iter_audio_files(root: str):
    """Yield audio file paths under ``root`` in a stable, sorted order.

    Sorting per-directory keeps the scan output reproducible across
    machines where ``os.walk`` would otherwise return entries in
    filesystem order.
    """
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if os.path.splitext(name)[1].lower() in AUDIO_EXTS:
                yield os.path.join(dirpath, name)
