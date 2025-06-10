"""Quality signals computed from raw waveform samples.

First cut: loudness and clipping. Silence / SNR / VAD come later.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("audiocurate.quality")

CLIP_THRESHOLD = 0.999
SILENCE_FLOOR_DB = -50.0
_EPS = 1e-10


@dataclass
class QualitySignals:
    clipping_ratio: float = 0.0
    rms_db: float = -120.0
    peak_db: float = -120.0
    n_samples: int = 0

    def as_dict(self) -> dict:
        return {
            "clipping_ratio": round(self.clipping_ratio, 6),
            "rms_db": round(self.rms_db, 3),
            "peak_db": round(self.peak_db, 3),
        }


def to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    return x.mean(axis=0).astype(np.float32, copy=False)


def _amp_to_db(amp: float) -> float:
    return float(20.0 * np.log10(max(amp, _EPS)))


def clipping_ratio(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.count_nonzero(np.abs(x) >= CLIP_THRESHOLD) / x.size)


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = np.sqrt(np.mean(np.square(x, dtype=np.float64)) + _EPS)
    return _amp_to_db(rms)


def peak_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return _amp_to_db(float(np.max(np.abs(x))))




def analyze(samples: np.ndarray, sr: int) -> QualitySignals:
    x = to_mono(samples)
    if x.size == 0:
        return QualitySignals(n_samples=0)
    return QualitySignals(
        clipping_ratio=clipping_ratio(x),
        rms_db=rms_db(x),
        peak_db=peak_db(x),
        n_samples=int(x.size),
    )
