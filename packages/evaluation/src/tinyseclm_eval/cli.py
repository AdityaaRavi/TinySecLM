"""Expose offline aggregation and error-analysis artifact generation by CLI.

``tinysec-eval aggregate`` reads per-example predictions produced by an
evaluation run, writes a structured summary, and emits inspectable error cases.
Model execution itself remains the responsibility of Inspect AI.
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from tinyseclm_eval.aggregate import aggregate_predictions, read_predictions, write_error_artifacts

app = typer.Typer(no_args_is_help=True, help="Aggregate TinySecLM evaluation artifacts.")


@app.callback()
def main() -> None:
    """Aggregate exported per-example predictions."""


@app.command()
def aggregate(
    predictions: Annotated[Path, typer.Option(help="Per-sample prediction JSONL.")],
    output: Annotated[Path, typer.Option(help="Aggregate summary JSON.")],
    errors: Annotated[
        Path | None, typer.Option(help="Error-analysis JSONL; defaults next to summary.")
    ] = None,
) -> None:
    """Compute metrics and emit inspectable error artifacts."""
    records = read_predictions(predictions)
    summary = aggregate_predictions(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    errors_path = errors or output.with_name(f"{output.stem}-errors.jsonl")
    write_error_artifacts(errors_path, records)
    typer.echo(f"wrote summary to {output} and errors to {errors_path}")
