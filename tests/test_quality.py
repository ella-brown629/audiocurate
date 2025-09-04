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


def test_snr_zero_on_silence(silence, sr):
    # Degenerate input must not produce a huge or negative SNR.
    assert quality.est_snr_db(silence, sr) == 0.0


def test_snr_positive_on_speech_like(sr):
    # Bursts of tone separated by quiet -> measurable dynamic range.
    t = quality_signal_with_gaps(sr)
    assert quality.est_snr_db(t, sr) > 5.0


def quality_signal_with_gaps(sr):
    seg = np.zeros(sr, dtype=np.float32)
    loud = 0.5 * np.sin(2 * np.pi * 200 * np.arange(sr // 2) / sr)
    seg[: sr // 2] = loud.astype(np.float32)
    return seg


def test_analyze_returns_all_fields(clean_tone, sr):
    sig = analyze(clean_tone, sr)
    d = sig.as_dict()
    for key in ("clipping_ratio", "rms_db", "peak_db", "silence_ratio", "est_snr_db", "vad_ratio"):
        assert key in d


def test_analyze_empty_signal():
    sig = analyze(np.zeros(0, dtype=np.float32), 16000)
    assert sig.n_samples == 0


def test_to_mono_downmix():
    stereo = np.stack([np.ones(100), np.zeros(100)]).astype(np.float32)
    mono = quality.to_mono(stereo)
    assert mono.shape == (100,)
    assert np.allclose(mono, 0.5)
