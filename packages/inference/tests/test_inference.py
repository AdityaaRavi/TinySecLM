"""Verify deterministic mock inference through the canonical async protocol.

The tests cover phishing and benign fixture behavior, assessment metadata, and
stable offline responses without loading weights or contacting an endpoint.
"""

import pytest

from tinyseclm_core.schemas import Message, SecurityAnalysisRequest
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
