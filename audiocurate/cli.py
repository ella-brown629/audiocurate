"""Command line entry point.

Subcommands mirror the pipeline stages:

    audiocurate scan   <root> -o manifest.jsonl
    audiocurate filter <in> -o <out> [-c config.yaml]
    audiocurate dedup  <in> -o <out>
    audiocurate split  <in> -o <out> [-c config.yaml] [--seed N]
    audiocurate report <in> [--json]

We use click for the nested commands; it gives us help text and type
coercion for free. Logging verbosity is controlled by ``-v/-vv`` on the
group.
"""

from __future__ import annotations

import json
import logging
import sys

import click

from . import __version__, dedup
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
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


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
@click.option("--no-fingerprint", is_flag=True, help="Skip dedup fingerprints.")
@click.option("--probe-seconds", type=float, default=30.0, show_default=True,
              help="Decode at most this many seconds per file for quality.")
def scan(root: str, output: str, no_quality: bool, no_fingerprint: bool, probe_seconds: float) -> None:
    """Walk ROOT, probe every audio file, and write a manifest."""
    try:
        from tqdm import tqdm
    except ImportError:  # tqdm is optional; degrade to a plain counter
        tqdm = None

    opts = ScanOptions(
        with_quality=not no_quality,
        with_fingerprint=not no_fingerprint,
        probe_seconds=probe_seconds,
    )

    bar = tqdm(unit="file", desc="scan") if tqdm else None

    def progress(n: int) -> None:
        if bar is not None:
            bar.update(1)

    records = scan_tree(root, opts, on_progress=progress)
    n = write_manifest(output, records)
    if bar is not None:
        bar.close()
    click.echo(f"scanned -> {n} records written to {output}")


@main.command()
@click.argument("manifest", type=click.Path(exists=True))
@click.option("-o", "--output", required=True, help="Filtered manifest output path.")
@click.option("-c", "--config", "config_path", type=click.Path(exists=True),
              help="YAML config with a `filter:` block.")
@click.option("--report/--no-report", default=True, help="Print a drop-reason summary.")
def filter(manifest: str, output: str, config_path: str, report: bool) -> None:
    """Drop records that fail the configured quality thresholds."""
    cfg = load_config(config_path).filter if config_path else FilterConfig()
    result = apply_filters(read_manifest(manifest), cfg)
    write_manifest(output, result.kept)
    if report:
        click.echo(json.dumps(result.summary(), indent=2))


@main.command()
@click.argument("manifest", type=click.Path(exists=True))
@click.option("-o", "--output", required=True, help="Deduplicated manifest output path.")
@click.option("--near/--exact-only", default=True, help="Also group near-duplicates by fingerprint.")
@click.option("--max-distance", type=int, default=8, show_default=True,
              help="Hamming distance gate for near-duplicates.")
def dedup_cmd(manifest: str, output: str, near: bool, max_distance: int) -> None:
    """Remove exact and (optionally) near-duplicate audio."""
    records = list(read_manifest(manifest))
    groups = dedup.group_exact((r.id, r.content_hash) for r in records if r.content_hash)
    if near:
        fps = [(r.id, r.fingerprint) for r in records if r.fingerprint]
        groups += dedup.group_near(fps, max_distance=max_distance)
    drop = dedup.select_survivors(groups)
    kept = [r for r in records if r.id not in drop]
    write_manifest(output, kept)
    click.echo(f"dedup: {len(records)} -> {len(kept)} ({len(drop)} dropped, {len(groups)} groups)")


# click does not allow a command literally named `dedup` alongside the
# imported module, so register it under the right name explicitly.
dedup_cmd.name = "dedup"
main.add_command(dedup_cmd)


@main.command()
@click.argument("manifest", type=click.Path(exists=True))
@click.option("-o", "--output", required=True, help="Split manifest output path.")
@click.option("-c", "--config", "config_path", type=click.Path(exists=True),
              help="YAML config with a `split:` block.")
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
    stats = split_stats(records)
    click.echo(json.dumps(stats.as_dict(), indent=2))


@main.command()
@click.argument("manifest", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Emit the summary as JSON.")
def report(manifest: str, as_json: bool) -> None:
    """Print summary statistics for a manifest."""
    summary = summarize(read_manifest(manifest))
    if as_json:
        click.echo(json.dumps(summary, indent=2))
    else:
        click.echo(render_text(summary))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
