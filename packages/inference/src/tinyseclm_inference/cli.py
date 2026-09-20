"""Analyze one message through a configured inference backend from the shell.

The ``tinysec-infer analyze`` command builds a canonical request, selects a
backend through the explicit factory, awaits analysis, and prints the canonical
JSON response. Environment handling stays at this application boundary.
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated

import typer

from tinyseclm_core.schemas import Message, SecurityAnalysisRequest
from tinyseclm_inference.factory import SecurityModelInferenceConfig, create_model

app = typer.Typer(no_args_is_help=True, help="Analyze messages through a configured backend.")


@app.callback()
def main() -> None:
    """Run a message through one explicit inference backend."""


@app.command()
def analyze(
    text: Annotated[str, typer.Option(help="Untrusted message text to analyze.")],
    backend: Annotated[str, typer.Option()] = "mock",
    model_name: Annotated[str, typer.Option()] = "mock-security-model",
    base_url: Annotated[str, typer.Option()] = "http://localhost:11434/v1",
    local_model_path: Annotated[
        Path | None,
        typer.Option(help="Local Hugging Face checkpoint directory for local-transformers."),
    ] = None,
    local_device: Annotated[
        str, typer.Option(help="Torch device: auto, mps, cuda, or cpu.")
    ] = "auto",
    local_torch_dtype: Annotated[
        str, typer.Option(help="Transformers dtype, for example auto, float16, or bfloat16.")
    ] = "auto",
    mlx_adapter_path: Annotated[
        Path | None,
        typer.Option(help="MLX LoRA adapter directory for the local-mlx backend."),
    ] = None,
) -> None:
    """Analyze one sender message and print the canonical response."""
    model = create_model(
        SecurityModelInferenceConfig(
            backend=backend,
            model_name=model_name,
            base_url=base_url,
            api_key=os.getenv("TINYSEC_OPENAI_API_KEY") or None,
            local_model_path=local_model_path,
            local_device=local_device,
            local_torch_dtype=local_torch_dtype,
            mlx_adapter_path=mlx_adapter_path,
        )
    )
    response = asyncio.run(
        model.analyze(SecurityAnalysisRequest(messages=[Message(role="sender", text=text)]))
    )
    typer.echo(json.dumps(response.model_dump(mode="json"), indent=2, sort_keys=True))
