# audiocurate

A small command-line tool and library for curating audio/speech
datasets. It walks a directory tree, probes each file, computes cheap
quality signals, drops the obviously-broken clips, and writes a manifest
plus a summary report.

## Install

```
pip install -e .
```

Requires Python 3.9+. Core dependencies are numpy, soundfile, pandas,
pyyaml and click.

## How it works

```
  scan   -> probe headers + compute quality signals  -> raw.jsonl
  filter -> apply threshold rules from a config       -> filtered.jsonl
  report -> summary statistics over a manifest        -> (stdout / json)
```

Quality signals are plain numpy DSP: clipping ratio, RMS/peak loudness,
silence ratio, and an SNR estimate.

## CLI

```
audiocurate scan   <root> -o <manifest> [--no-quality] [--probe-seconds N]
audiocurate filter <manifest> -o <out> [-c config.yaml]
audiocurate report <manifest> [--json]
```

### Filter

```
$ audiocurate filter raw.jsonl -o filtered.jsonl -c configs/default.yaml
{"kept": 7813, "dropped": 596, "by_reason": {"max_silence_ratio": 311, ...}}
```

## Config

Filter thresholds live in a YAML file; every key is optional.

```yaml
filter:
  min_duration_sec: 1.0
  max_clipping_ratio: 0.01
  min_rms_db: -45.0
  max_silence_ratio: 0.6
```

## License

BSD-3-Clause. Copyright (c) 2025 Wu Yunling.
