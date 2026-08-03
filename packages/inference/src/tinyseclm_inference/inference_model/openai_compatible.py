"""Adapt a chat-completions endpoint to ``SecurityModelInferenceInterface``.

The backend renders the versioned prompt, performs an async HTTP request with an
explicit timeout, parses the returned text through the canonical parser, and
records raw output and transport metadata. It assumes no particular commercial
provider and keeps endpoint details out of callers.
"""

import time
from pathlib import Path
from typing import Any

import httpx

from tinyseclm_core.parsing import parse_assessment
from tinyseclm_core.prompts import load_prompt
from tinyseclm_core.schemas import (
    InferenceModelMetadata,
    SecurityAnalysisRequest,
    SecurityAnalysisResponse,
)


class OpenAICompatibleChatCompletionsInference:
    """Inference adapter for a configured chat-completions-compatible server.

    Use this backend when a local or hosted runtime exposes the commonly used
    ``/chat/completions`` HTTP contract. An instance stores the server URL, model
    name, optional API key, request timeout, decoding settings, and an explicitly
    loaded prompt template. ``analyze`` renders canonical messages, performs the
    async HTTP request, validates the returned assessment, and records raw output,
    latency, model identity, token counts, and parse warnings. No provider is
    hardcoded, and provider-specific response data does not escape this class.
    """

    backend_name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        temperature: float = 0.0,
        max_output_tokens: int = 128,
        prompt_path: Path = Path("configs/prompts/phishing_binary_v1.txt"),
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.prompt = load_prompt(prompt_path)

    async def analyze(self, request: SecurityAnalysisRequest) -> SecurityAnalysisResponse:
        """Call chat completions and parse the canonical JSON assessment."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": self.prompt.render(request.messages)}],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            response.raise_for_status()
        latency_ms = (time.perf_counter() - started) * 1000
        body: dict[str, Any] = response.json()
        try:
            raw_output = str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                "compatible endpoint response lacks choices[0].message.content"
            ) from exc
        parsed = parse_assessment(raw_output)
        raw_usage = body.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        assessment = parsed.assessment.model_copy(
            update={
                "model_metadata": InferenceModelMetadata(
                    backend=self.backend_name,
                    model_name=self.model_name,
                    model_revision=body.get("model"),
                    latency_ms=latency_ms,
                    input_token_count=usage.get("prompt_tokens"),
                    output_token_count=usage.get("completion_tokens"),
                    raw_output=raw_output,
                    parsing_warnings=list(parsed.warnings),
                )
            }
        )
        return SecurityAnalysisResponse(
            assessment=assessment,
            request_id=request.request_id,
            warnings=list(parsed.warnings),
        )
