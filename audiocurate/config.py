"""YAML config loading for the CLI."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import yaml

from .filters import FilterConfig

log = logging.getLogger("audiocurate.config")


@dataclass
class PipelineConfig:
    filter: FilterConfig = field(default_factory=FilterConfig)
    raw: dict = field(default_factory=dict)


def load_config(path: str) -> PipelineConfig:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping, got {type(data).__name__}")
    filt = FilterConfig.from_dict(data.get("filter", {}) or {})
    return PipelineConfig(filter=filt, raw=data)
