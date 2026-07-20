"""Small FastAPI dependency accessors."""

from fastapi import Request

from tinyseclm_api.settings import Settings
from tinyseclm_inference.protocol import SecurityModel


def get_model(request: Request) -> SecurityModel:
    """Return the application-scoped inference backend."""
    model: SecurityModel = request.app.state.model
    return model


def get_settings(request: Request) -> Settings:
    """Return application-scoped typed settings."""
    settings: Settings = request.app.state.settings
    return settings
