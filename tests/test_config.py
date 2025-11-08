import os

from audiocurate.config import load_config

_YAML = """
filter:
  min_duration_sec: 1.5
  max_clipping_ratio: 0.02
split:
  train: 0.8
  dev: 0.1
  test: 0.1
  seed: 99
  group_by: speaker
"""


def _write(tmp_path, text):
    p = os.path.join(tmp_path, "c.yaml")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    return p


def test_loads_filter_block(tmp_path):
    cfg = load_config(_write(tmp_path, _YAML))
    assert cfg.filter.min_duration_sec == 1.5
    assert cfg.filter.max_clipping_ratio == 0.02


def test_loads_split_block(tmp_path):
    cfg = load_config(_write(tmp_path, _YAML))
    assert cfg.split.seed == 99
    assert cfg.split.group_by == "speaker"


def test_unknown_section_is_ignored(tmp_path):
    cfg = load_config(_write(tmp_path, _YAML + "\nbogus:\n  x: 1\n"))
    assert cfg.filter.min_duration_sec == 1.5


def test_empty_config(tmp_path):
    cfg = load_config(_write(tmp_path, ""))
    assert cfg.filter.min_duration_sec is None
