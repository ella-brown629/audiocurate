import os

from audiocurate.manifest import Record, load_records, read_manifest, write_manifest


def test_jsonl_roundtrip(tmp_path, sample_records):
    p = os.path.join(tmp_path, "m.jsonl")
    write_manifest(p, sample_records)
    back = load_records(p)
    assert len(back) == len(sample_records)
    assert back[0].id == sample_records[0].id
    assert back[0].quality["rms_db"] == sample_records[0].quality["rms_db"]


def test_tsv_roundtrip(tmp_path, sample_records):
    p = os.path.join(tmp_path, "m.tsv")
    write_manifest(p, sample_records)
    back = load_records(p)
    assert len(back) == len(sample_records)
    assert back[0].path == sample_records[0].path


def test_streaming_read_is_lazy(tmp_path, sample_records):
    p = os.path.join(tmp_path, "m.jsonl")
    write_manifest(p, sample_records)
    it = read_manifest(p)
    first = next(it)
    assert isinstance(first, Record)


def test_from_json_defaults_id_to_path():
    r = Record.from_json({"path": "/x/y.wav"})
    assert r.id == "/x/y.wav"


def test_tsv_preserves_split(tmp_path, sample_records):
    for i, r in enumerate(sample_records):
        r.split = "train" if i % 2 else "dev"
        r.shard = i // 5
    p = os.path.join(tmp_path, "m.tsv")
    write_manifest(p, sample_records)
    back = load_records(p)
    assert back[0].split in ("train", "dev")
    assert back[0].shard is not None
