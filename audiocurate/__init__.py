"""audiocurate -- curate and quality-filter audio datasets.

The package is organised as a small pipeline:

    scan   -> probe files + compute quality signals
    filter -> drop records that fail configurable thresholds
    split  -> deterministic train/dev/test partition + sharding
    report -> summary statistics over a manifest

Most callers only need the high level helpers re-exported here; the
submodules are importable directly when you want finer control.
"""

from .probe import AudioInfo, probe_file
from .quality import QualitySignals, analyze
from .manifest import Record, read_manifest, write_manifest
from .filters import FilterConfig, apply_filters
from .split import split_records, SplitConfig

__all__ = [
    "AudioInfo",
    "probe_file",
    "QualitySignals",
    "analyze",
    "Record",
    "read_manifest",
    "write_manifest",
    "FilterConfig",
    "apply_filters",
    "split_records",
    "SplitConfig",
    "__version__",
]

__version__ = "0.5.0"
