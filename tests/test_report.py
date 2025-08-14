from audiocurate.report import render_text, summarize, to_frame


def test_summary_basic(sample_records):
    s = summarize(sample_records)
    assert s["n_files"] == len(sample_records)
    assert s["total_hours"] > 0


def test_summary_empty():
    s = summarize([])
    assert s["n_files"] == 0


def test_frame_columns(sample_records):
    df = to_frame(sample_records)
    assert "duration_sec" in df.columns
    assert "rms_db" in df.columns
    assert len(df) == len(sample_records)


def test_render_text_runs(sample_records):
    for i, r in enumerate(sample_records):
        r.split = "train" if i < 15 else "dev"
    text = render_text(summarize(sample_records))
    assert "files" in text
    assert "train" in text


def test_quality_percentiles_present(sample_records):
    s = summarize(sample_records)
    assert "rms_db" in s["quality"]
    assert "50%" in s["quality"]["rms_db"]
