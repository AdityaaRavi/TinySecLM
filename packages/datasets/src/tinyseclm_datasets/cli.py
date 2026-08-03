"""Provide command-line entry points for the canonical dataset lifecycle.

The ``tinysec-data`` commands list explicit adapters, convert native records to
JSONL, validate cross-record invariants, and summarize labels and splits. This
module handles user-facing output while conversion and validation stay reusable.
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from tinyseclm_datasets.io import read_jsonl, write_jsonl
from tinyseclm_datasets.registry import DATASET_ADAPTERS
from tinyseclm_datasets.validation import dataset_stats, validate_records

app = typer.Typer(no_args_is_help=True, help="Manage canonical TinySecLM datasets.")


@app.command("list")
def list_adapters() -> None:
    """List available explicit adapters."""
    for name, adapter_type in sorted(DATASET_ADAPTERS.items()):
        metadata = adapter_type.metadata
        typer.echo(
            f"{name}\tversion={metadata.version}\tlicense={metadata.license_id or 'unknown'}"
        )


@app.command()
def convert(
    dataset: Annotated[str, typer.Option(help="Registered adapter name.")],
    output: Annotated[Path, typer.Option(help="Destination canonical JSONL.")],
) -> None:
    """Convert a registered dataset to validated canonical JSONL."""
    adapter_type = DATASET_ADAPTERS.get(dataset)
    if adapter_type is None:
        raise typer.BadParameter(f"unknown dataset {dataset!r}; choose {sorted(DATASET_ADAPTERS)}")
    report = adapter_type().convert()
    issues = validate_records(report.records)
    if issues:
        for issue in issues:
            typer.echo(f"ERROR {issue.code}: {issue.message}: {issue.example_ids}", err=True)
        raise typer.Exit(1)
    write_jsonl(output, report.records)
    typer.echo(f"wrote {len(report.records)} canonical records to {output}")
    if report.skipped:
        typer.echo(json.dumps({"skipped": report.skipped}, indent=2), err=True)
        raise typer.Exit(2)


@app.command()
def validate(path: Path) -> None:
    """Validate a canonical JSONL file and cross-record invariants."""
    records = read_jsonl(path)
    issues = validate_records(records)
    if issues:
        for issue in issues:
            typer.echo(f"ERROR {issue.code}: {issue.message}: {issue.example_ids}", err=True)
        raise typer.Exit(1)
    typer.echo(f"valid: {len(records)} records")


@app.command()
def stats(path: Path) -> None:
    """Print dataset counts as stable JSON."""
    typer.echo(json.dumps(dataset_stats(read_jsonl(path)), indent=2, sort_keys=True))
