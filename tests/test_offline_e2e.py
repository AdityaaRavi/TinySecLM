"""Exercise the complete TinySecLM fixture workflow without external services.

This integration test converts native fixtures to canonical JSONL, renders the
prompt, obtains and parses mock predictions, aggregates metrics, and verifies the
same backend through the FastAPI endpoint. It is the repository's no-network
pipeline confidence check.
"""

from pathlib import Path

import httpx
import pytest

from tinyseclm_api.app import create_app
from tinyseclm_api.settings import TinySecApiSettings
from tinyseclm_core.parsing import parse_assessment
from tinyseclm_core.prompts import load_prompt
from tinyseclm_core.schemas import SecurityAnalysisRequest
from tinyseclm_datasets.adapters.fixture_dataset import FixtureDatasetAdapter
from tinyseclm_datasets.io import read_jsonl, write_jsonl
from tinyseclm_eval.aggregate import aggregate_predictions
from tinyseclm_inference.inference_model.mock import (
    DeterministicMockSecurityModelInference,
)


@pytest.mark.asyncio
async def test_complete_offline_fixture_flow(tmp_path: Path) -> None:
    converted = FixtureDatasetAdapter().convert()
    assert not converted.skipped
    canonical_path = tmp_path / "canonical.jsonl"
    write_jsonl(canonical_path, converted.records)
    examples = read_jsonl(canonical_path)
    prompt = load_prompt(Path("configs/prompts/phishing_binary_v1.txt"))
    model = DeterministicMockSecurityModelInference()
    predictions: list[dict[str, object]] = []
    for example in examples:
        assert example.messages[0].text in prompt.render(example.messages)
        response = await model.analyze(SecurityAnalysisRequest(messages=example.messages))
        metadata = response.assessment.model_metadata
        assert metadata is not None and metadata.raw_output is not None
        parsed = parse_assessment(metadata.raw_output)
        predictions.append(
            {
                "example_id": example.example_id,
                "label": example.label.value,
                "prediction": parsed.assessment.label.value,
                "parse_valid": True,
                "raw_output": metadata.raw_output,
                "latency_ms": metadata.latency_ms,
                "run_metadata": {
                    "backend": metadata.backend,
                    "model": metadata.model_name,
                    "dataset": example.provenance.source_dataset,
                    "dataset_version": example.provenance.source_version,
                    "prompt_path": str(prompt.path),
                    "prompt_sha256": prompt.sha256,
                },
            }
        )
    summary = aggregate_predictions(predictions)
    assert summary["total_records"] == 6
    assert summary["valid_structured_output_rate"] == 1.0

    app = create_app(TinySecApiSettings(), model)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        api_response = await client.post(
            "/v1/analyze",
            json={"messages": [message.model_dump() for message in examples[1].messages]},
        )
    assert api_response.status_code == 200
    assert api_response.json()["assessment"]["label"] == predictions[1]["prediction"]
