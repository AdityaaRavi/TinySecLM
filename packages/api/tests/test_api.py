"""Exercise the FastAPI service through its public HTTP contract.

These tests mount the application in memory with the deterministic mock backend
and verify health, analysis, validation, and configurable local CORS behavior
without opening a network port or contacting an external model.
"""

import json

import httpx
import pytest

from tinyseclm_api.app import create_app
from tinyseclm_api.settings import TinySecApiSettings
from tinyseclm_inference.inference_model.local_transformers import (
    LocalTransformersSecurityModelInference,
)
from tinyseclm_inference.inference_model.mock import (
    DeterministicMockSecurityModelInference,
)


@pytest.fixture
def app():  # type: ignore[no-untyped-def]
    return create_app(TinySecApiSettings(), DeterministicMockSecurityModelInference())


def test_settings_accept_comma_separated_cors_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINYSEC_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    assert TinySecApiSettings().cors_origins == [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def test_app_configures_local_transformers_without_loading_weights(tmp_path) -> None:  # type: ignore[no-untyped-def]
    app = create_app(
        TinySecApiSettings(
            backend="local-transformers",
            model_name="Qwen2.5-0.5B-Instruct",
            local_model_path=tmp_path,
        )
    )
    assert isinstance(app.state.model, LocalTransformersSecurityModelInference)


@pytest.mark.asyncio
async def test_health(app) -> None:  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "backend": "mock",
        "model": "mock-security-model",
        "api_schema_version": "v1",
    }


@pytest.mark.asyncio
async def test_analyze(app) -> None:  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/analyze",
            json={"messages": [{"role": "sender", "text": "Verify your password now"}]},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["assessment"]["label"] == "phishing"
    assert payload["assessment"]["model_metadata"]["backend"] == "mock"


@pytest.mark.asyncio
async def test_experiments_lists_completed_metric_summaries(tmp_path) -> None:  # type: ignore[no-untyped-def]
    run_directory = tmp_path / "qwen-base-validation"
    run_directory.mkdir()
    (run_directory / "run-metadata.json").write_text(
        json.dumps(
            {
                "run_id": "qwen-base-validation",
                "backend": "local-mlx",
                "model": "Qwen2.5-1.5B-Instruct",
                "dataset": "MeAJOR",
                "dataset_version": "2.0",
                "dataset_split": "validation",
            }
        )
    )
    (run_directory / "summary.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-09-20T00:00:00+00:00",
                "precision": 0.8,
                "recall": 0.9,
                "f1": 0.85,
                "false_positive_rate": 0.1,
                "valid_structured_output_rate": 1.0,
                "average_latency_ms": 120.0,
                "total_records": 50,
            }
        )
    )
    application = create_app(
        TinySecApiSettings(experiments_dir=tmp_path), DeterministicMockSecurityModelInference()
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(application), base_url="http://test"
    ) as client:
        response = await client.get("/v1/experiments")
    assert response.status_code == 200
    assert response.json()[0]["metrics"]["f1"] == 0.85
