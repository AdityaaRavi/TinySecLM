"""Public import surface for the TinySecLM local HTTP API package.

The module re-exports the default FastAPI application and its factory so local
servers can import ``app`` while tests and embedders can construct isolated app
instances with explicit settings and inference backends.
"""

from tinyseclm_api.app import app, create_app

__all__ = ["app", "create_app"]
