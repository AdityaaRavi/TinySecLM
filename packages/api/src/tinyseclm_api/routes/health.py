"""Service health endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from tinyseclm_api.dependencies import get_model
from tinyseclm_core.versioning import API_SCHEMA_VERSION
from tinyseclm_inference.protocol import SecurityModel

router = APIRouter()


class HealthResponse(BaseModel):
    """Non-sensitive service identity and readiness."""

    status: str
    backend: str
    model: str
    api_schema_version: str


@router.get("/health", response_model=HealthResponse)
async def health(model: Annotated[SecurityModel, Depends(get_model)]) -> HealthResponse:
    """Report service readiness without invoking the model."""
    return HealthResponse(
        status="ok",
        backend=model.backend_name,
        model=model.model_name,
        api_schema_version=API_SCHEMA_VERSION,
    )
