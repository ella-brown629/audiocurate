"""Generate a tiny synthetic corpus to try the pipeline end-to-end.

Writes a handful of WAV files (tones, noise, silence, a clipped clip) to
a directory so you can run `audiocurate scan` against something real
without needing a dataset on hand.

    python examples/make_synthetic_corpus.py /tmp/corpus
"""

from __future__ import annotations

import os
import sys

import numpy as np
import soundfile as sf

SR = 16000


def _tone(freq, seconds=2.0, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def main(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    clips = {
        "clean_220.wav": _tone(220),
        "clean_440.wav": _tone(440),
        "quiet.wav": _tone(330, amp=0.005),
        "clipped.wav": np.clip(_tone(200, amp=2.0), -1.0, 1.0),
        "silence.wav": np.zeros(SR * 2, dtype=np.float32),
        "dup_of_220.wav": _tone(220),  # exact duplicate
    }
    for name, data in clips.items():
        sf.write(os.path.join(out_dir, name), data, SR)
    print(f"wrote {len(clips)} clips to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/corpus")
