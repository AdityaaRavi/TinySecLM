"""Stable async model inference protocol."""

from typing import Protocol

from tinyseclm_core.schemas import AnalysisRequest, AnalysisResponse


class SecurityModel(Protocol):
    """One swappable runtime boundary for all clients."""

    backend_name: str
    model_name: str

    async def analyze(self, request: AnalysisRequest) -> AnalysisResponse:
        """Analyze untrusted message content and return a canonical response."""
        ...
