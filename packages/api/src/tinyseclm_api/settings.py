"""Define and validate environment-backed configuration for the local API.

``TinySecApiSettings`` centralizes backend selection, OpenAI-compatible connection
options, request timeouts, local CORS origins, and privacy-safe logging defaults.
The application factory consumes this model rather than reading environment
variables throughout the service.
"""

from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class TinySecApiSettings(BaseSettings):
    """Typed process configuration used to assemble the local API service.

    ``create_app`` instantiates this model from ``TINYSEC_*`` environment values
    and an optional local ``.env`` file. It stores backend/model selection,
    OpenAI-compatible connection and decoding options, outer request timeout,
    privacy-sensitive content-logging opt-in, and allowed development CORS
    origins. Bounds on timeouts and generation settings reject unsafe or mistaken
    configuration before the server accepts requests; API keys are never exposed
    through health responses or normal logs.
    """

    model_config = SettingsConfigDict(env_prefix="TINYSEC_", env_file=".env", extra="ignore")

    backend: str = "mock"
    model_name: str = "mock-security-model"
    openai_base_url: str = "http://localhost:11434/v1"
    openai_api_key: str | None = None
    openai_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    temperature: float = Field(default=0.0, ge=0, le=2)
    max_output_tokens: int = Field(default=128, gt=0, le=4096)
    local_model_path: Path | None = None
    local_device: str = "auto"
    local_torch_dtype: str = "auto"
    mlx_adapter_path: Path | None = None
    experiments_dir: Path = Path("runs")
    request_timeout_seconds: float = Field(default=45.0, gt=0, le=600)
    log_message_content: bool = False
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_origins(cls, value: object) -> object:
        """Accept a comma-separated environment variable or a list."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value
