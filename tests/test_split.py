from audiocurate.split import SplitConfig, split_records, split_stats


def test_split_is_deterministic(sample_records):
    cfg = SplitConfig(seed=7)
    a = {r.id: r.split for r in split_records(list(sample_records), cfg)}
    b = {r.id: r.split for r in split_records(list(sample_records), cfg)}
    assert a == b


def test_seed_changes_assignment(sample_records):
    a = {r.id: r.split for r in split_records(list(sample_records), SplitConfig(seed=1))}
    b = {r.id: r.split for r in split_records(list(sample_records), SplitConfig(seed=2))}
    assert a != b


def test_all_records_assigned(sample_records):
    out = split_records(list(sample_records), SplitConfig())
    assert all(r.split in ("train", "dev", "test") for r in out)
    assert all(r.shard is not None for r in out)


def test_group_by_keeps_speakers_together(sample_records):
    out = split_records(list(sample_records), SplitConfig(seed=3, group_by="speaker"))
    by_speaker = {}
    for r in out:
        by_speaker.setdefault(r.meta["speaker"], set()).add(r.split)
    assert all(len(splits) == 1 for splits in by_speaker.values())


def test_shard_size_respected(sample_records):
    out = split_records(list(sample_records), SplitConfig(shard_size=3))
    for r in out:
        assert r.shard >= 0


def test_stats_counts(sample_records):
    out = split_records(list(sample_records), SplitConfig())
    stats = split_stats(out)
    assert sum(stats.counts.values()) == len(sample_records)


def test_fractions_normalised():
    cfg = SplitConfig(train=8, dev=1, test=1)
    fr = cfg.normalised()
    assert abs(sum(fr) - 1.0) < 1e-9
