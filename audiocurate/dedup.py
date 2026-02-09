"""Duplicate and near-duplicate detection.

Two levels are offered:

* ``content_hash`` -- an exact byte hash of the decoded samples. Two
  files with identical PCM (e.g. the same clip re-encoded losslessly, or
  literally copied) collapse to the same key.
* ``fingerprint``  -- a coarse perceptual signature built from a low
  resolution log-mel-ish energy grid, quantised hard. Near-duplicates
  (a re-encode, a small trim, a gain change) tend to share a prefix of
  this signature, so we can group them with a Hamming distance gate.

This is deliberately not an industrial audio fingerprinter. It is meant
to catch the obvious dataset hygiene problems -- the same utterance
appearing many times -- not to be robust to time-stretching.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .quality import to_mono

log = logging.getLogger("audiocurate.dedup")

# Size of the coarse energy grid used for the perceptual fingerprint.
_FP_BANDS = 16
_FP_FRAMES = 32


def content_hash(samples: np.ndarray) -> str:
    """Exact SHA-1 over quantised mono PCM.

    We quantise to int16 first so that float round-trips through
    different decoders still hash equal.
    """
    x = to_mono(samples)
    q = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    return hashlib.sha1(q.tobytes()).hexdigest()


def fingerprint(samples: np.ndarray, sr: int) -> str:
    """Coarse perceptual fingerprint as a hex string.

    Build a small ``_FP_BANDS x _FP_FRAMES`` energy grid, take the sign of
    the time-derivative within each band, and pack the bits. Similar
    audio yields a similar bit pattern; see :func:`hamming`.
    """
    x = to_mono(samples)
    if x.size < _FP_FRAMES:
        # Pad short clips so the grid is well defined.
        x = np.pad(x, (0, _FP_FRAMES - x.size))

    # Split into _FP_FRAMES chunks, each into _FP_BANDS sub-bands, and
    # take log energy. This is a stand-in for a mel spectrogram that
    # avoids an FFT dependency on the hot path.
    chunks = np.array_split(x, _FP_FRAMES)
    grid = np.zeros((_FP_FRAMES, _FP_BANDS), dtype=np.float64)
    for i, c in enumerate(chunks):
        bands = np.array_split(c, _FP_BANDS) if c.size >= _FP_BANDS else [c] * _FP_BANDS
        for j, b in enumerate(bands[:_FP_BANDS]):
            grid[i, j] = np.log(np.mean(np.square(b)) + 1e-10)

    # Bit = does energy rise vs. the previous frame in this band?
    diff = np.diff(grid, axis=0) > 0
    bits = np.packbits(diff.astype(np.uint8).ravel())
    return bits.tobytes().hex()


def hamming(a: str, b: str) -> int:
    """Hamming distance between two equal-length hex fingerprints."""
    if len(a) != len(b):
        # Different fingerprint versions -- treat as maximally distant.
        return max(len(a), len(b)) * 4
    ba = bytes.fromhex(a)
    bb = bytes.fromhex(b)
    return sum(bin(x ^ y).count("1") for x, y in zip(ba, bb))


@dataclass
class DupGroup:
    """One cluster of duplicate/near-duplicate records."""

    key: str
    members: list  # list of record ids (paths)
    exact: bool

    @property
    def size(self) -> int:
        return len(self.members)


def group_exact(items: Iterable[tuple[str, str]]) -> list[DupGroup]:
    """Group ``(id, content_hash)`` pairs by identical hash."""
    buckets: dict[str, list[str]] = defaultdict(list)
    for rid, h in items:
        buckets[h].append(rid)
    groups = [DupGroup(key=h, members=m, exact=True) for h, m in buckets.items() if len(m) > 1]
    log.debug("found %d exact duplicate groups", len(groups))
    return groups


def group_near(items: list[tuple[str, str]], max_distance: int = 8) -> list[DupGroup]:
    """Greedy near-duplicate grouping over ``(id, fingerprint)`` pairs.

    O(n^2) in the number of items -- fine for a per-shard pass, but the
    caller should bucket by duration first on a huge corpus.

    FIXME: a real implementation would LSH the fingerprints; the greedy
    scan is good enough for the dataset sizes we have hit so far.
    """
    groups: list[DupGroup] = []
    used = [False] * len(items)
    for i in range(len(items)):
        if used[i]:
            continue
        rid_i, fp_i = items[i]
        members = [rid_i]
        for j in range(i + 1, len(items)):
            if used[j]:
                continue
            if hamming(fp_i, items[j][1]) <= max_distance:
                members.append(items[j][0])
                used[j] = True
        if len(members) > 1:
            used[i] = True
            groups.append(DupGroup(key=fp_i, members=members, exact=False))
    log.debug("found %d near-duplicate groups (d<=%d)", len(groups), max_distance)
    return groups


def select_survivors(groups: list[DupGroup]) -> set[str]:
    """Pick which ids to DROP, keeping the first member of each group.

    Keeping the first (records arrive in sorted path order, so this is
    deterministic) and dropping the rest.
    """
    drop: set[str] = set()
    for g in groups:
        drop.update(g.members[1:])
    return drop
