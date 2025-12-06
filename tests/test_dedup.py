import numpy as np

from audiocurate import dedup


def _tone(freq=200.0, sr=16000, seconds=1.0):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_content_hash_stable():
    x = _tone()
    assert dedup.content_hash(x) == dedup.content_hash(x.copy())


def test_content_hash_differs():
    assert dedup.content_hash(_tone(200)) != dedup.content_hash(_tone(400))


def test_exact_grouping():
    items = [("a", "h1"), ("b", "h1"), ("c", "h2"), ("d", "h3")]
    groups = dedup.group_exact(items)
    assert len(groups) == 1
    assert set(groups[0].members) == {"a", "b"}


def test_select_survivors_keeps_first():
    items = [("a", "h1"), ("b", "h1"), ("c", "h1")]
    groups = dedup.group_exact(items)
    drop = dedup.select_survivors(groups)
    assert drop == {"b", "c"}


def test_fingerprint_self_distance_zero():
    fp = dedup.fingerprint(_tone(), 16000)
    assert dedup.hamming(fp, fp) == 0


def test_near_grouping_identical():
    fp = dedup.fingerprint(_tone(), 16000)
    items = [("a", fp), ("b", fp), ("c", dedup.fingerprint(_tone(800), 16000))]
    groups = dedup.group_near(items, max_distance=4)
    members = {m for g in groups for m in g.members}
    assert "a" in members and "b" in members
