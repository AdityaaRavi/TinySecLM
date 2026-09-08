"""Implement the versioned endpoint that analyzes untrusted message content.

The route validates the request, delegates to ``SecurityModelInferenceInterface`` with
an explicit timeout, returns the canonical response, and translates expected
backend failures into sanitized HTTP errors. Logging is metadata-only unless
the developer has deliberately enabled content logging.
"""

import asyncio
import json
import logging
import time
import uuid
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException

from tinyseclm_api.dependencies import get_model, get_settings
from tinyseclm_api.settings import TinySecApiSettings
from tinyseclm_core.errors import ModelInferenceRuntimeError, ModelOutputError
from tinyseclm_core.schemas import SecurityAnalysisRequest, SecurityAnalysisResponse
from tinyseclm_inference.protocol import SecurityModelInferenceInterface

router = APIRouter(prefix="/v1")
logger = logging.getLogger("tinyseclm.api")


def _log_event(event: str, **fields: object) -> None:
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True))


@router.post("/analyze", response_model=SecurityAnalysisResponse)
async def analyze(
    request: SecurityAnalysisRequest,
    model: Annotated[SecurityModelInferenceInterface, Depends(get_model)],
    settings: Annotated[TinySecApiSettings, Depends(get_settings)],
) -> SecurityAnalysisResponse:
    """Analyze messages without logging their contents by default."""
    request_id = request.request_id or str(uuid.uuid4())
    total_characters = sum(len(message.text) for message in request.messages)
    started = time.perf_counter()
    fields: dict[str, object] = {
        "request_id": request_id,
        "message_count": len(request.messages),
        "character_count": total_characters,
        "backend": model.backend_name,
    }
    if settings.log_message_content:
        fields["development_message_content"] = [message.text for message in request.messages]
    _log_event("analysis_started", **fields)
    try:
        async with asyncio.timeout(settings.request_timeout_seconds):
            response = await model.analyze(request.model_copy(update={"request_id": request_id}))
    except TimeoutError as exc:
        _log_event("analysis_failed", request_id=request_id, error_category="timeout")
        raise HTTPException(status_code=504, detail="model analysis timed out") from exc
    except (httpx.HTTPError, ModelInferenceRuntimeError, ModelOutputError, ValueError) as exc:
        _log_event("analysis_failed", request_id=request_id, error_category=type(exc).__name__)
        raise HTTPException(
            status_code=502, detail="model backend returned an invalid response"
        ) from exc
    _log_event(
        "analysis_completed",
        request_id=request_id,
        backend=model.backend_name,
        latency_ms=round((time.perf_counter() - started) * 1000, 3),
    )
    return response
