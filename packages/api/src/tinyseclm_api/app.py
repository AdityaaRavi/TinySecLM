"""Compose and launch the FastAPI service around an inference backend.

This application boundary creates settings and models, installs local CORS
policy, registers the health and analysis routes, and exposes the Uvicorn entry
point. Request handling and model behavior remain in their dedicated modules.
"""

import logging

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from tinyseclm_api.routes.analyze import router as analyze_router
from tinyseclm_api.routes.experiments import router as experiments_router
from tinyseclm_api.routes.health import router as health_router
from tinyseclm_api.settings import TinySecApiSettings
from tinyseclm_core.versioning import API_SCHEMA_VERSION
from tinyseclm_inference.factory import SecurityModelInferenceConfig, create_model
from tinyseclm_inference.protocol import SecurityModelInferenceInterface


def create_app(
    settings: TinySecApiSettings | None = None,
    model: SecurityModelInferenceInterface | None = None,
) -> FastAPI:
    """Create an API instance with an optionally injected backend for tests."""
    active_settings = settings or TinySecApiSettings()
    active_model = model or create_model(
        SecurityModelInferenceConfig(
            backend=active_settings.backend,
            model_name=active_settings.model_name,
            base_url=active_settings.openai_base_url,
            api_key=active_settings.openai_api_key,
            timeout_seconds=active_settings.openai_timeout_seconds,
            temperature=active_settings.temperature,
            max_output_tokens=active_settings.max_output_tokens,
            local_model_path=active_settings.local_model_path,
            local_device=active_settings.local_device,
            local_torch_dtype=active_settings.local_torch_dtype,
            mlx_adapter_path=active_settings.mlx_adapter_path,
        )
    )
    application = FastAPI(
        title="TinySecLM Local API",
        version=API_SCHEMA_VERSION,
        description="Stable, privacy-conscious boundary for interchangeable security models.",
    )
    application.state.settings = active_settings
    application.state.model = active_model
    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    application.include_router(health_router)
    application.include_router(analyze_router)
    application.include_router(experiments_router)
    return application


app = create_app()


def run() -> None:
    """Start the local development service."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    uvicorn.run("tinyseclm_api.app:app", host="127.0.0.1", port=8000, reload=False)
