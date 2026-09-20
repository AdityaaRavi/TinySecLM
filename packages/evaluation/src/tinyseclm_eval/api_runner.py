"""Evaluate the active TinySecLM HTTP backend and persist immutable run artifacts.

This module deliberately talks only to the versioned HTTP API.  It therefore
evaluates MLX, Transformers, and future runtimes through the same canonical
boundary, while the generic aggregation package remains independent of a model
runtime.  Each completed run is a self-contained directory suitable for the
playground's experiment inventory.
"""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from tinyseclm_core.schemas import CanonicalSecurityExample
from tinyseclm_datasets.io import read_jsonl
from tinyseclm_eval.aggregate import aggregate_predictions, write_error_artifacts
from tinyseclm_eval.metadata import collect_run_metadata

_REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class TinySecApiEvaluationConfig:
    """Explicit inputs for a local API evaluation run."""

    dataset_path: Path
    split: str
    api_base_url: str
    output_dir: Path
    run_id: str
    adapter_label: str | None = None
    allow_protected_test: bool = False
    examples_per_label: int | None = None
    sample_seed: str | None = None


def select_evaluation_examples(
    examples: list[CanonicalSecurityExample],
    *,
    examples_per_label: int | None,
    sample_seed: str | None,
) -> list[CanonicalSecurityExample]:
    """Optionally select a deterministic balanced subset for quick comparisons."""
    if examples_per_label is None:
        return examples
    if examples_per_label <= 0:
        raise ValueError("examples_per_label must be greater than zero")
    if not sample_seed:
        raise ValueError("examples_per_label requires a non-empty sample_seed")
    selected: list[CanonicalSecurityExample] = []
    for label in ("benign", "phishing"):
        matching = [example for example in examples if example.label.value == label]
        if len(matching) < examples_per_label:
            raise ValueError(f"only {len(matching)} {label} records available for requested sample")
        selected.extend(
            sorted(
                matching,
                key=lambda example: hashlib.sha256(
                    f"{sample_seed}\0{example.example_id}".encode()
                ).hexdigest(),
            )[:examples_per_label]
        )
    return sorted(selected, key=lambda example: example.example_id)


async def run_tinysec_api_evaluation(config: TinySecApiEvaluationConfig) -> dict[str, Any]:
    """Score one frozen canonical split through the configured local API.

    The caller must explicitly opt in before the protected test split can be
    read.  A non-empty output directory is refused so a result cannot silently
    overwrite an earlier experiment.
    """
    if config.split == "test" and not config.allow_protected_test:
        raise ValueError("refusing protected test evaluation without --allow-protected-test")
    if config.output_dir.exists() and any(config.output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {config.output_dir}")
    split_examples = [
        example
        for example in read_jsonl(config.dataset_path)
        if example.split.value == config.split
    ]
    if not split_examples:
        raise ValueError(f"no records for split {config.split!r} in {config.dataset_path}")
    examples = select_evaluation_examples(
        split_examples,
        examples_per_label=config.examples_per_label,
        sample_seed=config.sample_seed,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    api_base_url = config.api_base_url.rstrip("/")
    predictions_path = config.output_dir / "predictions.jsonl"
    async with httpx.AsyncClient(base_url=api_base_url, timeout=600.0) as client:
        health = await client.get("/health")
        health.raise_for_status()
        health_payload = health.json()
        run_metadata: dict[str, Any] = {
            **collect_run_metadata(_REPO_ROOT),
            "run_id": config.run_id,
            "backend": health_payload["backend"],
            "model": health_payload["model"],
            "dataset_path": str(config.dataset_path),
            "dataset_split": config.split,
            "dataset": examples[0].provenance.source_dataset,
            "dataset_version": examples[0].provenance.source_version,
            "api_base_url": api_base_url,
            "adapter_label": config.adapter_label,
            "selection": (
                {
                    "examples_per_label": config.examples_per_label,
                    "sample_seed": config.sample_seed,
                    "total_examples": len(examples),
                }
                if config.examples_per_label is not None
                else {"method": "all records", "total_examples": len(examples)}
            ),
        }
        predictions: list[dict[str, Any]] = []
        with predictions_path.open("w", encoding="utf-8") as handle:
            for example in examples:
                try:
                    response = await client.post(
                        "/v1/analyze",
                        json={"messages": [message.model_dump() for message in example.messages]},
                    )
                    response.raise_for_status()
                    payload = response.json()
                    assessment = payload["assessment"]
                    model_metadata = assessment.get("model_metadata") or {}
                    prediction: dict[str, Any] = {
                        "example_id": example.example_id,
                        "label": example.label.value,
                        "prediction": assessment["label"],
                        "parse_valid": True,
                        "risk_score": assessment["risk_score"],
                        "raw_output": model_metadata.get("raw_output"),
                        "latency_ms": model_metadata.get("latency_ms"),
                    }
                except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                    prediction = {
                        "example_id": example.example_id,
                        "label": example.label.value,
                        "prediction": None,
                        "parse_valid": False,
                        "raw_output": None,
                        "failure": str(exc),
                    }
                if not predictions:
                    prediction["run_metadata"] = run_metadata
                predictions.append(prediction)
                handle.write(json.dumps(prediction, sort_keys=True) + "\n")
                handle.flush()
    summary = aggregate_predictions(predictions)
    summary_path = config.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_error_artifacts(config.output_dir / "errors.jsonl", predictions)
    (config.output_dir / "run-metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def run_tinysec_api_evaluation_synchronously(config: TinySecApiEvaluationConfig) -> dict[str, Any]:
    """Provide the synchronous CLI boundary for the asynchronous HTTP runner."""
    return asyncio.run(run_tinysec_api_evaluation(config))
