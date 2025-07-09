"""Command line entry point.

For now the only subcommand is `scan`; filtering/report/split land later.
"""

from __future__ import annotations

import logging
import sys

import click

from . import __version__
from .manifest import write_manifest
from .scan import ScanOptions, scan_tree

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
@click.option("-o", "--output", required=True, help="Output manifest (.jsonl).")
@click.option("--no-quality", is_flag=True, help="Skip waveform decoding / quality signals.")
@click.option("--probe-seconds", type=float, default=30.0, show_default=True)
def scan(root: str, output: str, no_quality: bool, probe_seconds: float) -> None:
    """Walk ROOT, probe every audio file, and write a manifest."""
    opts = ScanOptions(with_quality=not no_quality, probe_seconds=probe_seconds)
    n = write_manifest(output, scan_tree(root, opts))
    click.echo(f"scanned -> {n} records written to {output}")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
