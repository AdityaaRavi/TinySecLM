"""Define the runtime-neutral contract implemented by every model backend.

The API, command-line tools, and future clients reason only about canonical
requests and responses plus non-sensitive backend identity. Async behavior and
explicit metadata let local and remote runtimes remain interchangeable.
"""

from typing import Protocol

from tinyseclm_core.schemas import SecurityAnalysisRequest, SecurityAnalysisResponse


class SecurityModelInferenceInterface(Protocol):
    """Async interface that every swappable inference backend must satisfy.

    The API and command-line client depend on this protocol rather than a model
    provider or local runtime. Implementations expose non-sensitive backend and
    model identifiers and translate a canonical ``SecurityAnalysisRequest`` into a
    canonical ``SecurityAnalysisResponse``. Provider request shapes, credentials, prompt
    serialization, and raw response parsing stay inside the implementation.
    """

    backend_name: str
    model_name: str

    async def analyze(self, request: SecurityAnalysisRequest) -> SecurityAnalysisResponse:
        """Analyze untrusted message content and return a canonical response."""
        ...
