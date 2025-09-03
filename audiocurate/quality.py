"""Quality signals computed from raw waveform samples.

Everything here is plain numpy DSP -- no model dependency -- so it runs
fast enough to sweep a large corpus. The signals are intentionally cheap
and interpretable:

* ``clipping_ratio``  -- fraction of samples at/near full scale
* ``rms_db``          -- overall loudness in dBFS
* ``peak_db``         -- peak level in dBFS
* ``silence_ratio``   -- fraction of frames below a silence floor
* ``est_snr_db``      -- crude SNR from the gap between speech and noise
                          energy percentiles
* ``vad_ratio``       -- fraction of frames passing an energy VAD gate

The estimates are heuristics, not ground truth, but they are stable and
good enough to throw away the obviously broken files (all-silence,
clipped, far too quiet) before a more expensive pipeline runs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("audiocurate.quality")

# A sample within this distance of full scale counts as clipped. Real
# encoders rarely hit exactly 1.0, so we leave a small margin.
CLIP_THRESHOLD = 0.999

# Frames quieter than this (dBFS) are treated as silence for the silence
# and VAD ratios.
SILENCE_FLOOR_DB = -50.0

_EPS = 1e-10


@dataclass
class QualitySignals:
    """Per-file quality measurements, all derived from one window."""

    clipping_ratio: float = 0.0
    rms_db: float = -120.0
    peak_db: float = -120.0
    silence_ratio: float = 1.0
    est_snr_db: float = 0.0
    vad_ratio: float = 0.0
    n_samples: int = 0

    def as_dict(self) -> dict:
        return {
            "clipping_ratio": round(self.clipping_ratio, 6),
            "rms_db": round(self.rms_db, 3),
            "peak_db": round(self.peak_db, 3),
            "silence_ratio": round(self.silence_ratio, 6),
            "est_snr_db": round(self.est_snr_db, 3),
            "vad_ratio": round(self.vad_ratio, 6),
        }


def to_mono(x: np.ndarray) -> np.ndarray:
    """Collapse ``(channels, n)`` (or ``(n,)``) to a 1-D mono signal."""
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    return x.mean(axis=0).astype(np.float32, copy=False)


def _amp_to_db(amp: float) -> float:
    return float(20.0 * np.log10(max(amp, _EPS)))


def clipping_ratio(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    clipped = np.abs(x) >= CLIP_THRESHOLD
    return float(np.count_nonzero(clipped) / x.size)


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = np.sqrt(np.mean(np.square(x, dtype=np.float64)) + _EPS)
    return _amp_to_db(rms)


def peak_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return _amp_to_db(float(np.max(np.abs(x))))


def _frame(x: np.ndarray, sr: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    """Slice a signal into overlapping frames -> shape ``(n_frames, win)``.

    Returns an empty array when the signal is shorter than one frame.
    """
    win = max(1, int(sr * frame_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    if x.size < win:
        return np.empty((0, win), dtype=np.float32)
    n_frames = 1 + (x.size - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    return x[idx]


def _frame_db(frames: np.ndarray) -> np.ndarray:
    """Per-frame RMS in dBFS."""
    if frames.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    rms = np.sqrt(np.mean(np.square(frames.astype(np.float64)), axis=1) + _EPS)
    return 20.0 * np.log10(np.maximum(rms, _EPS))


def silence_ratio(x: np.ndarray, sr: int, floor_db: float = SILENCE_FLOOR_DB) -> float:
    frames = _frame(x, sr)
    db = _frame_db(frames)
    if db.size == 0:
        return 1.0
    return float(np.count_nonzero(db < floor_db) / db.size)


def vad_energy_ratio(x: np.ndarray, sr: int, margin_db: float = 12.0) -> float:
    """Fraction of frames whose energy clears an adaptive noise floor.

    The floor is the 10th percentile of frame energy plus ``margin_db``.
    It is an energy gate, not a real VAD, but it tracks how much of a
    clip is plausibly speech vs. background.
    """
    frames = _frame(x, sr)
    db = _frame_db(frames)
    if db.size == 0:
        return 0.0
    noise_floor = np.percentile(db, 10.0)
    gate = noise_floor + margin_db
    return float(np.count_nonzero(db > gate) / db.size)


def est_snr_db(x: np.ndarray, sr: int) -> float:
    """Estimate SNR from the spread of frame energies.

    Speech frames sit near the high percentile of energy, noise near the
    low percentile. The difference is a rough SNR. For an all-silence or
    constant signal the percentiles collapse and we return 0 dB rather
    than a meaningless huge/negative number.
    """
    frames = _frame(x, sr)
    db = _frame_db(frames)
    if db.size < 4:
        return 0.0
    speech = np.percentile(db, 95.0)
    noise = np.percentile(db, 5.0)
    snr = float(speech - noise)
    # Guard against degenerate clips (all silence -> ~0 spread).
    if not np.isfinite(snr) or snr < 0.0:
        return 0.0
    return snr


def analyze(samples: np.ndarray, sr: int) -> QualitySignals:
    """Compute every quality signal for one clip.

    ``samples`` may be mono ``(n,)`` or multichannel ``(channels, n)``;
    multichannel input is downmixed to mono first.
    """
    x = to_mono(samples)
    if x.size == 0:
        log.debug("empty signal passed to analyze()")
        return QualitySignals(n_samples=0)
    return QualitySignals(
        clipping_ratio=clipping_ratio(x),
        rms_db=rms_db(x),
        peak_db=peak_db(x),
        silence_ratio=silence_ratio(x, sr),
        est_snr_db=est_snr_db(x, sr),
        vad_ratio=vad_energy_ratio(x, sr),
        n_samples=int(x.size),
    )
