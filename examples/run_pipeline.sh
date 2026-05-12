#!/usr/bin/env bash
# End-to-end example: scan a corpus, filter, dedup, split, report.
#
# Usage: ./examples/run_pipeline.sh /path/to/audio_corpus out/
set -euo pipefail

ROOT="${1:?usage: run_pipeline.sh <audio_root> <out_dir>}"
OUT="${2:?usage: run_pipeline.sh <audio_root> <out_dir>}"
CONFIG="configs/default.yaml"

mkdir -p "$OUT"

echo ">> scanning $ROOT"
audiocurate -v scan "$ROOT" -o "$OUT/raw.jsonl" --probe-seconds 30

echo ">> filtering with $CONFIG"
audiocurate filter "$OUT/raw.jsonl" -o "$OUT/filtered.jsonl" -c "$CONFIG"

echo ">> de-duplicating"
audiocurate dedup "$OUT/filtered.jsonl" -o "$OUT/deduped.jsonl"

echo ">> splitting (seeded)"
audiocurate split "$OUT/deduped.jsonl" -o "$OUT/manifest.jsonl" -c "$CONFIG"

echo ">> report"
audiocurate report "$OUT/manifest.jsonl"

# Also emit a TSV copy for spreadsheets.
audiocurate report "$OUT/manifest.jsonl" --json > "$OUT/summary.json"
echo ">> done, manifest at $OUT/manifest.jsonl"
