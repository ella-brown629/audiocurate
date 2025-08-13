from audiocurate.filters import FilterConfig, apply_filters


def test_min_duration_drops_short(sample_records):
    cfg = FilterConfig(min_duration_sec=5.0)
    res = apply_filters(sample_records, cfg)
    assert all(r.duration_sec >= 5.0 for r in res.kept)
    assert res.reasons["min_duration_sec"] == res.n_dropped


def test_min_rms_drops_quiet(sample_records):
    cfg = FilterConfig(min_rms_db=-30.0)
    res = apply_filters(sample_records, cfg)
    assert all(r.quality["rms_db"] >= -30.0 for r in res.kept)


def test_no_constraints_keeps_all(sample_records):
    res = apply_filters(sample_records, FilterConfig())
    assert res.n_kept == len(sample_records)
    assert res.n_dropped == 0


def test_from_dict_ignores_unknown_keys(caplog):
    cfg = FilterConfig.from_dict({"min_rms_db": -25.0, "bogus": 1})
    assert cfg.min_rms_db == -25.0


def test_summary_shape(sample_records):
    cfg = FilterConfig(min_duration_sec=5.0, min_snr_db=100.0)
    res = apply_filters(sample_records, cfg)
    summary = res.summary()
    assert summary["kept"] + summary["dropped"] == len(sample_records)
    assert "by_reason" in summary


def test_allowed_channels(sample_records):
    sample_records[0].channels = 2
    cfg = FilterConfig(allowed_channels=[1])
    res = apply_filters(sample_records, cfg)
    assert all(r.channels == 1 for r in res.kept)
