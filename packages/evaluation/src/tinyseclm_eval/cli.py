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
from tinyseclm_eval.api_runner import (
    TinySecApiEvaluationConfig,
    run_tinysec_api_evaluation_synchronously,
)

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


@app.command("run-api")
def run_api(
    dataset: Annotated[Path, typer.Option(help="Frozen canonical JSONL dataset.")],
    output_dir: Annotated[Path, typer.Option(help="New external result directory.")],
    run_id: Annotated[str, typer.Option(help="Stable identifier for this model run.")],
    adapter_label: Annotated[
        str | None, typer.Option(help="Human-readable adapter name; omit for the base model.")
    ] = None,
    split: Annotated[str, typer.Option(help="Canonical split to evaluate.")] = "validation",
    api_base_url: Annotated[str, typer.Option(help="Running local TinySecLM API URL.")] = (
        "http://127.0.0.1:8000"
    ),
    allow_protected_test: Annotated[
        bool, typer.Option(help="Required before reading the protected test split.")
    ] = False,
    examples_per_label: Annotated[
        int | None,
        typer.Option(help="Optional deterministic balanced sample size for each label."),
    ] = None,
    sample_seed: Annotated[
        str | None,
        typer.Option(help="Required fixed seed when selecting a balanced sample."),
    ] = None,
) -> None:
    """Evaluate the active API model and write predictions, errors, and metrics."""
    summary = run_tinysec_api_evaluation_synchronously(
        TinySecApiEvaluationConfig(
            dataset_path=dataset,
            split=split,
            api_base_url=api_base_url,
            output_dir=output_dir,
            run_id=run_id,
            adapter_label=adapter_label,
            allow_protected_test=allow_protected_test,
            examples_per_label=examples_per_label,
            sample_seed=sample_seed,
        )
    )
    typer.echo(
        f"wrote {summary['total_records']} predictions and metrics to {output_dir} "
        f"(F1={summary['f1']:.3f}, FPR={summary['false_positive_rate']:.3f})"
    )
