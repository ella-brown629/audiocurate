import numpy as np

from audiocurate import quality
from audiocurate.quality import analyze


def test_silence_is_mostly_silent(silence, sr):
    assert quality.silence_ratio(silence, sr) > 0.99
    assert quality.rms_db(silence) < -100


def test_tone_is_not_silent(clean_tone, sr):
    assert quality.silence_ratio(clean_tone, sr) < 0.05
    assert -30 < quality.rms_db(clean_tone) < -5


def test_clipping_detected(clipped):
    assert quality.clipping_ratio(clipped) > 0.1


def test_clean_tone_has_no_clipping(clean_tone):
    assert quality.clipping_ratio(clean_tone) == 0.0


def test_analyze_returns_basic_fields(clean_tone, sr):
    d = analyze(clean_tone, sr).as_dict()
    for key in ("clipping_ratio", "rms_db", "peak_db", "silence_ratio"):
        assert key in d


def test_to_mono_downmix():
    stereo = np.stack([np.ones(100), np.zeros(100)]).astype(np.float32)
    mono = quality.to_mono(stereo)
    assert mono.shape == (100,)
    assert np.allclose(mono, 0.5)
