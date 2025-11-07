"""Command line entry point.

Subcommands: scan, filter, split, report. (dedup lands later.)
"""

from __future__ import annotations

import json
import logging
import sys

import click

from . import __version__
from .config import load_config
from .filters import FilterConfig, apply_filters
from .manifest import read_manifest, write_manifest
from .report import render_text, summarize
from .scan import ScanOptions, scan_tree
from .split import SplitConfig, split_records, split_stats

log = logging.getLogger("audiocurate")


def _setup_logging(verbose: int) -> None:
    level = logging.WARNING
    if verbose == 1:
        level = logging.INFO
    elif verbose >= 2:
        level = logging.DEBUG
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="audiocurate")
@click.option("-v", "--verbose", count=True, help="Increase log verbosity (-v info, -vv debug).")
@click.pass_context
def main(ctx: click.Context, verbose: int) -> None:
    """Curate and quality-filter audio datasets into reproducible manifests."""
    _setup_logging(verbose)
    ctx.ensure_object(dict)


@main.command()
@click.argument("root", type=click.Path(exists=True, file_okay=False))
@click.option("-o", "--output", required=True, help="Output manifest (.jsonl/.tsv).")
@click.option("--no-quality", is_flag=True, help="Skip waveform decoding / quality signals.")
@click.option("--probe-seconds", type=float, default=30.0, show_default=True)
def scan(root: str, output: str, no_quality: bool, probe_seconds: float) -> None:
    """Walk ROOT, probe every audio file, and write a manifest."""
    opts = ScanOptions(with_quality=not no_quality, probe_seconds=probe_seconds)
    n = write_manifest(output, scan_tree(root, opts))
    click.echo(f"scanned -> {n} records written to {output}")


@main.command()
@click.argument("manifest", type=click.Path(exists=True))
@click.option("-o", "--output", required=True)
@click.option("-c", "--config", "config_path", type=click.Path(exists=True))
def filter(manifest: str, output: str, config_path: str) -> None:
    """Drop records that fail the configured quality thresholds."""
    cfg = load_config(config_path).filter if config_path else FilterConfig()
    result = apply_filters(read_manifest(manifest), cfg)
    write_manifest(output, result.kept)
    click.echo(json.dumps(result.summary(), indent=2))


@main.command()
@click.argument("manifest", type=click.Path(exists=True))
@click.option("-o", "--output", required=True)
@click.option("-c", "--config", "config_path", type=click.Path(exists=True))
@click.option("--seed", type=int, default=None, help="Override the split seed.")
@click.option("--group-by", default=None, help="Meta key to keep together (e.g. speaker).")
def split(manifest: str, output: str, config_path: str, seed: int, group_by: str) -> None:
    """Assign deterministic train/dev/test splits and shards."""
    cfg = load_config(config_path).split if config_path else SplitConfig()
    if seed is not None:
        cfg.seed = seed
    if group_by is not None:
        cfg.group_by = group_by
    records = split_records(read_manifest(manifest), cfg)
    write_manifest(output, records)
    click.echo(json.dumps(split_stats(records).as_dict(), indent=2))


@main.command()
@click.argument("manifest", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True)
def report(manifest: str, as_json: bool) -> None:
    """Print summary statistics for a manifest."""
    summary = summarize(read_manifest(manifest))
    click.echo(json.dumps(summary, indent=2) if as_json else render_text(summary))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
