"""YAML config loading for the CLI.

A single config file can carry the ``filter`` and ``split`` blocks so a
whole pipeline run is reproducible from one artifact. Unknown top-level
keys are ignored with a warning rather than being fatal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import yaml

from .filters import FilterConfig
from .split import SplitConfig

log = logging.getLogger("audiocurate.config")


@dataclass
class PipelineConfig:
    filter: FilterConfig = field(default_factory=FilterConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    raw: dict = field(default_factory=dict)


def load_config(path: str) -> PipelineConfig:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping, got {type(data).__name__}")

    filt = FilterConfig.from_dict(data.get("filter", {}) or {})
    split_block = data.get("split", {}) or {}
    split = SplitConfig(**{k: v for k, v in split_block.items() if k in SplitConfig.__dataclass_fields__})

    for key in set(data) - {"filter", "split"}:
        log.warning("ignoring unknown config section: %s", key)

    return PipelineConfig(filter=filt, split=split, raw=data)
