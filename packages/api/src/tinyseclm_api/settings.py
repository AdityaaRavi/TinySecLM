"""Typed environment settings for the local API."""

from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """TinySecLM service configuration loaded from TINYSEC_* variables."""

    model_config = SettingsConfigDict(env_prefix="TINYSEC_", env_file=".env", extra="ignore")

    backend: str = "mock"
    model_name: str = "mock-security-model"
    openai_base_url: str = "http://localhost:11434/v1"
    openai_api_key: str | None = None
    openai_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    temperature: float = Field(default=0.0, ge=0, le=2)
    max_output_tokens: int = Field(default=128, gt=0, le=4096)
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
