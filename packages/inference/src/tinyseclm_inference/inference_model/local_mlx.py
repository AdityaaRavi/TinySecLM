"""Run an MLX-compatible local language model, optionally with a LoRA adapter.

The Apple Silicon runtime is imported lazily so repository tests and the mock
API remain usable without MLX installed.  The model and adapter are loaded once
per process and all generation is serialized because one in-process MLX model
is shared by the local API and batch evaluator.
"""

import asyncio
import threading
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from tinyseclm_core.errors import ModelInferenceRuntimeError
from tinyseclm_core.parsing import parse_assessment
from tinyseclm_core.prompts import load_prompt
from tinyseclm_core.schemas import (
    InferenceModelMetadata,
    SecurityAnalysisRequest,
    SecurityAnalysisResponse,
)


class MlxSecurityModelInference:
    """Generate canonical security assessments with a local MLX checkpoint.

    ``model_path`` points to the converted MLX model directory.  When supplied,
    ``adapter_path`` must be the LoRA *directory* containing both
    ``adapter_config.json`` and ``adapters.safetensors``; MLX needs both files.
    No weights or input content leave the machine.
    """

    backend_name = "local-mlx"

    def __init__(
        self,
        *,
        model_path: Path,
        adapter_path: Path | None,
        model_name: str,
        temperature: float = 0.0,
        max_output_tokens: int = 128,
        prompt_path: Path = Path("configs/prompts/phishing_binary_v1.txt"),
    ) -> None:
        resolved_model_path = model_path.expanduser()
        if not resolved_model_path.is_dir():
            raise ValueError(f"MLX model path is not a directory: {resolved_model_path}")
        resolved_adapter_path = adapter_path.expanduser() if adapter_path is not None else None
        if resolved_adapter_path is not None and not resolved_adapter_path.is_dir():
            raise ValueError(f"MLX adapter path is not a directory: {resolved_adapter_path}")
        if (
            resolved_adapter_path is not None
            and not (resolved_adapter_path / "adapter_config.json").is_file()
        ):
            raise ValueError("MLX adapter directory does not contain adapter_config.json")
        if (
            resolved_adapter_path is not None
            and not (resolved_adapter_path / "adapters.safetensors").is_file()
        ):
            raise ValueError("MLX adapter directory does not contain adapters.safetensors")
        if not model_name.strip():
            raise ValueError("local model_name must not be empty")
        if temperature < 0:
            raise ValueError("temperature must be greater than or equal to zero")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be greater than zero")

        self.model_path = resolved_model_path
        self.adapter_path = resolved_adapter_path
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.prompt = load_prompt(prompt_path)
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._mlx_lm: Any | None = None
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()

    async def analyze(self, request: SecurityAnalysisRequest) -> SecurityAnalysisResponse:
        """Generate and parse one assessment without blocking the API event loop."""
        return await asyncio.to_thread(self._analyze_synchronously, request)

    def _analyze_synchronously(self, request: SecurityAnalysisRequest) -> SecurityAnalysisResponse:
        """Render the frozen prompt, generate once, and attach runtime metadata."""
        model, tokenizer, mlx_lm = self._get_runtime()
        chat_messages = [
            {"role": "system", "content": "Classify untrusted message content as requested."},
            {"role": "user", "content": self.prompt.render(request.messages)},
        ]
        prompt = tokenizer.apply_chat_template(
            chat_messages, add_generation_prompt=True, tokenize=False
        )
        started = time.perf_counter()
        with self._generation_lock:
            raw_output = mlx_lm.generate(
                model,
                tokenizer,
                prompt,
                max_tokens=self.max_output_tokens,
                sampler=import_module("mlx_lm.sample_utils").make_sampler(self.temperature, 1.0),
            ).strip()
        latency_ms = (time.perf_counter() - started) * 1000
        parsed = parse_assessment(raw_output)
        assessment = parsed.assessment.model_copy(
            update={
                "model_metadata": InferenceModelMetadata(
                    backend=self.backend_name,
                    model_name=self.model_name,
                    quantization="MLX 4-bit base checkpoint",
                    latency_ms=latency_ms,
                    input_token_count=len(tokenizer.encode(prompt)),
                    output_token_count=len(tokenizer.encode(raw_output)),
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

    def _get_runtime(self) -> tuple[Any, Any, Any]:
        """Load MLX weights and optional adapter exactly once."""
        with self._load_lock:
            if self._model is not None and self._tokenizer is not None and self._mlx_lm is not None:
                return self._model, self._tokenizer, self._mlx_lm
            try:
                mlx_lm = import_module("mlx_lm")
            except ImportError as exc:
                raise ModelInferenceRuntimeError(
                    "local MLX inference requires mlx-lm in this Python environment. "
                    "Use the MLX runtime virtual environment when starting the API."
                ) from exc
            try:
                model, tokenizer = mlx_lm.load(
                    str(self.model_path),
                    adapter_path=str(self.adapter_path) if self.adapter_path is not None else None,
                )
            except (OSError, ValueError) as exc:
                raise ModelInferenceRuntimeError(
                    "could not load the MLX model or adapter; verify the model directory and "
                    "that the adapter directory contains adapter_config.json and "
                    "adapters.safetensors"
                ) from exc
            self._model = model
            self._tokenizer = tokenizer
            self._mlx_lm = mlx_lm
            return model, tokenizer, mlx_lm
