"""Expose safe canonical-to-SFT conversion as ``tinysec-train prepare``.

The command loads canonical JSONL and a versioned prompt, parses requested
splits, enforces the explicit dangerous override for test data, and writes chat
or prompt-completion records. It never starts a training job.
"""

from pathlib import Path
from typing import Annotated, Literal

import typer

from tinyseclm_core.prompts import load_prompt
from tinyseclm_core.taxonomy import DatasetSplit
from tinyseclm_datasets.io import read_jsonl
from tinyseclm_training.prepare import prepare_records, write_training_jsonl

app = typer.Typer(no_args_is_help=True, help="Prepare SFT data without training a model.")


@app.callback()
def main() -> None:
    """Prepare SFT artifacts; training itself is intentionally out of scope."""


@app.command()
def prepare(
    input_path: Annotated[Path, typer.Option("--input", help="Canonical input JSONL.")],
    output: Annotated[Path, typer.Option(help="SFT output JSONL.")],
    output_format: Annotated[
        Literal["chat", "prompt-completion"], typer.Option("--format")
    ] = "chat",
    prompt_path: Annotated[Path, typer.Option("--prompt")] = Path(
        "configs/prompts/phishing_binary_v1.txt"
    ),
    splits: Annotated[
        str, typer.Option(help="Comma-separated canonical splits.")
    ] = "train,validation",
    dangerously_allow_test_split_for_training: Annotated[
        bool,
        typer.Option(
            "--dangerously-allow-test-split-for-training",
            help="Override protected-test refusal; never use the output for model training.",
        ),
    ] = False,
) -> None:
    """Prepare canonical examples in a common supervised format."""
    try:
        selected_splits = {
            DatasetSplit(value.strip()) for value in splits.split(",") if value.strip()
        }
        records = prepare_records(
            read_jsonl(input_path),
            load_prompt(prompt_path),
            output_format,
            selected_splits,
            allow_test_split_for_training=dangerously_allow_test_split_for_training,
        )
    except ValueError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    if DatasetSplit.TEST in selected_splits:
        typer.echo("WARNING: protected test records were explicitly included", err=True)
    write_training_jsonl(output, records)
    typer.echo(f"wrote {len(records)} {output_format} records to {output}")
