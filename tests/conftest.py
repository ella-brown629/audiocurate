"""Shared fixtures: synthetic waveforms and small manifests."""

from __future__ import annotations

import numpy as np
import pytest

from audiocurate.manifest import Record

SR = 16000


def tone(freq: float = 220.0, seconds: float = 1.0, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def noise(seconds: float = 1.0, sr: int = SR, amp: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amp * rng.standard_normal(int(seconds * sr))).astype(np.float32)


@pytest.fixture
def sr() -> int:
    return SR


@pytest.fixture
def clean_tone() -> np.ndarray:
    return tone()


@pytest.fixture
def silence() -> np.ndarray:
    return np.zeros(SR, dtype=np.float32)


@pytest.fixture
def clipped() -> np.ndarray:
    x = tone(amp=2.0)
    return np.clip(x, -1.0, 1.0)


@pytest.fixture
def sample_records() -> list[Record]:
    recs = []
    for i in range(20):
        recs.append(
            Record(
                id=f"f{i:03d}.wav",
                path=f"/data/f{i:03d}.wav",
                duration_sec=1.0 + i * 0.5,
                sample_rate=SR,
                channels=1,
                quality={
                    "rms_db": -20.0 - i,
                    "clipping_ratio": 0.0,
                    "silence_ratio": 0.1,
                    "est_snr_db": 25.0,
                    "vad_ratio": 0.8,
                    "peak_db": -3.0,
                },
                content_hash=f"hash{i % 17:02d}",
                fingerprint="00" * 30,
                meta={"speaker": f"spk{i % 4}"},
            )
        )
    return recs
