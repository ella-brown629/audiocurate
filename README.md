# audiocurate

A small command-line tool and library for curating audio/speech
datasets. It walks a directory tree, probes each file, computes cheap
quality signals, drops the obviously-broken clips, and emits a
reproducible train/dev/test manifest plus a summary report.

## Install

```
pip install -e .
```

Requires Python 3.9+. Core dependencies are numpy, soundfile, pandas,
pyyaml, click and tqdm.

## How it works

```
  scan   -> probe headers + compute quality signals  -> raw.jsonl
  filter -> apply threshold rules from a config       -> filtered.jsonl
  split  -> deterministic train/dev/test + sharding   -> manifest.jsonl
  report -> summary statistics over a manifest        -> (stdout / json)
```

Quality signals are plain numpy DSP: clipping ratio, RMS/peak loudness,
silence ratio, an energy-VAD ratio, and a crude SNR estimate.

## CLI

```
audiocurate scan   <root> -o <manifest> [--no-quality] [--probe-seconds N]
audiocurate filter <manifest> -o <out> [-c config.yaml]
audiocurate split  <manifest> -o <out> [-c config.yaml] [--seed N] [--group-by KEY]
audiocurate report <manifest> [--json]
```

### Split + report

```
$ audiocurate split deduped.jsonl -o manifest.jsonl -c configs/default.yaml
{"counts": {"train": 6731, "dev": 372, "test": 358}}
```

## Config

```yaml
filter:
  min_duration_sec: 1.0
  max_clipping_ratio: 0.01
  min_rms_db: -45.0
  max_silence_ratio: 0.6
  min_snr_db: 10.0

split:
  train: 0.90
  dev: 0.05
  test: 0.05
  seed: 1234
  shard_size: 2000
```

## Reproducibility

Splits are deterministic in the record id and the seed, not in iteration
order. The bucket for a file is `hash(seed:id)` mapped into `[0,1)`, so
re-running with the same seed reproduces the split. Use `--group-by
speaker` to keep a speaker in one split.

## License

BSD-3-Clause. Copyright (c) 2025 Wu Yunling.
