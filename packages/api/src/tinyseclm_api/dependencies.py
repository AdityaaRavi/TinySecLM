"""Expose application-scoped settings and models to FastAPI route handlers.

These small dependency functions read objects installed on ``app.state`` by
the application factory. They keep routes free of mutable module globals and
make API tests able to inject a deterministic model and explicit settings.
"""

from fastapi import Request

from tinyseclm_api.settings import TinySecApiSettings
from tinyseclm_inference.protocol import SecurityModelInferenceInterface


def get_model(request: Request) -> SecurityModelInferenceInterface:
    """Return the application-scoped inference backend."""
    model: SecurityModelInferenceInterface = request.app.state.model
    return model


def get_settings(request: Request) -> TinySecApiSettings:
    """Return application-scoped typed settings."""
    settings: TinySecApiSettings = request.app.state.settings
    return settings
