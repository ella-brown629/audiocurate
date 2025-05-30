"""Read audio headers and basic metadata.

Uses soundfile to read the header without decoding the whole file, which
matters when walking a large corpus. ``probe_file`` never raises for a
bad file -- it returns ``ok=False`` with an ``error`` string.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

log = logging.getLogger("audiocurate.probe")

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".opus"}


@dataclass
class AudioInfo:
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


def probe_file(path: str) -> AudioInfo:
    import soundfile as sf

    ext = os.path.splitext(path)[1].lower()
    try:
        info = sf.info(path)
        frames = int(info.frames)
        sr = int(info.samplerate)
        return AudioInfo(
            path=path,
            ok=True,
            sample_rate=sr,
            channels=int(info.channels),
            frames=frames,
            duration_sec=frames / sr if sr else 0.0,
            subtype=str(info.subtype or ""),
            bytes=os.path.getsize(path),
            ext=ext,
        )
    except Exception as exc:  # noqa: BLE001
        log.debug("probe failed for %s: %s", path, exc)
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        return AudioInfo(path=path, ok=False, error=str(exc), ext=ext, bytes=size)


def load_samples(path: str, max_seconds: Optional[float] = None) -> tuple[np.ndarray, int]:
    import soundfile as sf

    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = f.frames if max_seconds is None else min(f.frames, int(max_seconds * sr))
        data = f.read(frames=n, dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), sr


def iter_audio_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if os.path.splitext(name)[1].lower() in AUDIO_EXTS:
                yield os.path.join(dirpath, name)
