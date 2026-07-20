"""Explicit backend configuration and selection."""

from dataclasses import dataclass

from tinyseclm_inference.mock import MockSecurityModel
from tinyseclm_inference.openai_compatible import OpenAICompatibleSecurityModel
from tinyseclm_inference.protocol import SecurityModel


@dataclass(frozen=True)
class BackendConfig:
    """Configuration shared by the small explicit backend factory."""

    backend: str = "mock"
    model_name: str = "mock-security-model"
    base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    timeout_seconds: float = 30.0
    temperature: float = 0.0
    max_output_tokens: int = 128


def create_model(config: BackendConfig) -> SecurityModel:
    """Create a supported backend without dynamic imports."""
    if config.backend == "mock":
        return MockSecurityModel(model_name=config.model_name)
    if config.backend == "openai-compatible":
        return OpenAICompatibleSecurityModel(
            base_url=config.base_url,
            model_name=config.model_name,
            api_key=config.api_key,
            timeout_seconds=config.timeout_seconds,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
    raise ValueError("unsupported backend; choose 'mock' or 'openai-compatible'")
