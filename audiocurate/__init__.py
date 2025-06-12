"""audiocurate -- curate and quality-filter audio datasets."""

from .probe import AudioInfo, probe_file
from .quality import QualitySignals, analyze
from .manifest import Record, read_manifest, write_manifest

__all__ = [
    "AudioInfo",
    "probe_file",
    "QualitySignals",
    "analyze",
    "Record",
    "read_manifest",
    "write_manifest",
    "__version__",
]

__version__ = "0.1.0"
