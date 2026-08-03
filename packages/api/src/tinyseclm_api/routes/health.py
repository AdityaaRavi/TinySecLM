"""Describe service availability and the active inference configuration.

This module defines the typed health response and ``GET /health`` handler. It
reports non-sensitive backend, model, and API-version identifiers without
performing inference or exposing provider credentials.
"""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from tinyseclm_api.dependencies import get_model
from tinyseclm_core.versioning import API_SCHEMA_VERSION
from tinyseclm_inference.protocol import SecurityModelInferenceInterface

router = APIRouter()


class ApiHealthResponse(BaseModel):
    """Public, non-sensitive payload returned by ``GET /health``.

    Monitoring scripts and local clients use this response to confirm that the
    API process is ready and to identify the active backend, configured model,
    and API contract version without invoking inference. It deliberately stores
    no credentials, prompts, user messages, detailed runtime configuration, or
    model output.
    """

    status: str
    backend: str
    model: str
    api_schema_version: str


@router.get("/health", response_model=ApiHealthResponse)
async def health(
    model: Annotated[SecurityModelInferenceInterface, Depends(get_model)],
) -> ApiHealthResponse:
    """Report service readiness without invoking the model."""
    return ApiHealthResponse(
        status="ok",
        backend=model.backend_name,
        model=model.model_name,
        api_schema_version=API_SCHEMA_VERSION,
    )
