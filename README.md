# audiocurate

A small command-line tool for curating audio/speech datasets. It walks a
directory tree, probes each file, and computes cheap quality signals so
you can throw away the obviously-broken clips before training.

Early days — currently it can scan a tree and write a JSONL manifest.

## Install

```
pip install -e .
```

Requires Python 3.9+, numpy and soundfile.

## Usage

```
audiocurate scan ./corpus -o raw.jsonl
```

This writes one JSON record per file with duration, sample rate, channel
count and a quality block (clipping ratio, RMS/peak loudness, silence
ratio).

## License

BSD-3-Clause. Copyright (c) 2025 Wu Yunling.
