"""Verify deterministic mock inference through the canonical async protocol.

The tests cover phishing and benign fixture behavior, assessment metadata, and
stable offline responses without loading weights or contacting an endpoint.
"""

import pytest

from tinyseclm_core.schemas import Message, SecurityAnalysisRequest
from tinyseclm_inference.factory import SecurityModelInferenceConfig, create_model
from tinyseclm_inference.inference_model.local_mlx import MlxSecurityModelInference
from tinyseclm_inference.inference_model.local_transformers import (
    LocalTransformersSecurityModelInference,
)
from tinyseclm_inference.inference_model.mock import (
    DeterministicMockSecurityModelInference,
)


@pytest.mark.asyncio
async def test_mock_backend_flags_fixture_phishing() -> None:
    response = await DeterministicMockSecurityModelInference().analyze(
        SecurityAnalysisRequest(
            messages=[Message(role="sender", text="Urgent: verify your password")]
        )
    )
    assert response.assessment.label.value == "phishing"
    assert response.assessment.model_metadata is not None
    assert response.assessment.model_metadata.backend == "mock"


@pytest.mark.asyncio
async def test_mock_backend_is_deterministic() -> None:
    request = SecurityAnalysisRequest(messages=[Message(role="sender", text="Lunch is at noon")])
    first = await DeterministicMockSecurityModelInference().analyze(request)
    second = await DeterministicMockSecurityModelInference().analyze(request)
    assert first.assessment.label == second.assessment.label
    assert first.assessment.risk_score == second.assessment.risk_score


def test_local_transformers_factory_requires_a_checkpoint_path() -> None:
    with pytest.raises(ValueError, match="requires local_model_path"):
        create_model(
            SecurityModelInferenceConfig(
                backend="local-transformers",
                model_name="Qwen2.5-0.5B-Instruct",
            )
        )


def test_local_transformers_factory_defers_optional_runtime_imports(tmp_path) -> None:  # type: ignore[no-untyped-def]
    model = create_model(
        SecurityModelInferenceConfig(
            backend="local-transformers",
            model_name="Qwen2.5-0.5B-Instruct",
            local_model_path=tmp_path,
        )
    )
    assert isinstance(model, LocalTransformersSecurityModelInference)
    assert model.model_path == tmp_path


def test_local_mlx_factory_accepts_an_optional_adapter_directory(tmp_path) -> None:  # type: ignore[no-untyped-def]
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter_config.json").write_text("{}")
    (adapter_path / "adapters.safetensors").write_bytes(b"test")
    model = create_model(
        SecurityModelInferenceConfig(
            backend="local-mlx",
            model_name="Qwen2.5-1.5B-Instruct + LoRA",
            local_model_path=tmp_path,
            mlx_adapter_path=adapter_path,
        )
    )
    assert isinstance(model, MlxSecurityModelInference)
    assert model.adapter_path == adapter_path
