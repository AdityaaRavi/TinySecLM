import httpx
import pytest

from tinyseclm_api.app import create_app
from tinyseclm_api.settings import Settings
from tinyseclm_inference.mock import MockSecurityModel


@pytest.fixture
def app():  # type: ignore[no-untyped-def]
    return create_app(Settings(), MockSecurityModel())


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
