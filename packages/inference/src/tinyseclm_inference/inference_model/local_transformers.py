"""Run a locally stored Hugging Face causal language model for TinySecLM.

This backend is intended for a Qwen checkpoint directory copied to removable
storage.  It deliberately uses ``local_files_only=True``: loading the model
never contacts Hugging Face or any hosted inference provider.  ``torch`` and
``transformers`` are imported only when the first request arrives so ordinary
offline tests do not need the optional, heavyweight runtime dependencies.
"""

import asyncio
import threading
import time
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


class LocalTransformersSecurityModelInference:
    """Generate assessments with a local Qwen-compatible Transformers checkpoint.

    The checkpoint must be a complete Hugging Face directory containing its
    ``config.json``, tokenizer files, and model weight shards.  The model is
    loaded lazily and only from ``model_path``.  Generation is serialized per
    process because a single in-process model instance is not generally safe to
    use concurrently across accelerator backends.
    """

    backend_name = "local-transformers"

    def __init__(
        self,
        *,
        model_path: Path,
        model_name: str,
        device: str = "auto",
        torch_dtype: str = "auto",
        temperature: float = 0.0,
        max_output_tokens: int = 128,
        prompt_path: Path = Path("configs/prompts/phishing_binary_v1.txt"),
    ) -> None:
        resolved_path = model_path.expanduser()
        if not resolved_path.is_dir():
            raise ValueError(
                f"local model path is not a directory: {resolved_path}. "
                "Set TINYSEC_LOCAL_MODEL_PATH to the Qwen checkpoint directory."
            )
        if not model_name.strip():
            raise ValueError("local model_name must not be empty")
        if temperature < 0:
            raise ValueError("temperature must be greater than or equal to zero")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be greater than zero")

        self.model_path = resolved_path
        self.model_name = model_name
        self.requested_device = device
        self.torch_dtype = torch_dtype
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.prompt = load_prompt(prompt_path)
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._device: str | None = None
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()

    async def analyze(self, request: SecurityAnalysisRequest) -> SecurityAnalysisResponse:
        """Generate and validate a canonical JSON assessment without blocking the API loop."""
        return await asyncio.to_thread(self._analyze_synchronously, request)

    def _analyze_synchronously(self, request: SecurityAnalysisRequest) -> SecurityAnalysisResponse:
        """Load once, generate once, and translate the result to the canonical contract."""
        tokenizer, model, device = self._get_runtime()
        conversation_prompt = self.prompt.render(request.messages)
        chat_messages = [
            {"role": "system", "content": "Classify untrusted message content as requested."},
            {"role": "user", "content": conversation_prompt},
        ]
        encoded = tokenizer.apply_chat_template(
            chat_messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        input_ids = encoded.to(device)
        input_token_count = int(input_ids.shape[-1])
        generation_options: dict[str, Any] = {
            "max_new_tokens": self.max_output_tokens,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            generation_options.update({"do_sample": True, "temperature": self.temperature})
        else:
            generation_options["do_sample"] = False

        started = time.perf_counter()
        with self._generation_lock:
            generated_ids = model.generate(input_ids, **generation_options)
        latency_ms = (time.perf_counter() - started) * 1000
        completion_ids = generated_ids[0][input_token_count:]
        raw_output = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        parsed = parse_assessment(raw_output)
        assessment = parsed.assessment.model_copy(
            update={
                "model_metadata": InferenceModelMetadata(
                    backend=self.backend_name,
                    model_name=self.model_name,
                    model_revision=getattr(model.config, "_commit_hash", None),
                    latency_ms=latency_ms,
                    input_token_count=input_token_count,
                    output_token_count=int(completion_ids.shape[-1]),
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

    def _get_runtime(self) -> tuple[Any, Any, str]:
        """Import optional dependencies and initialize the checkpoint exactly once."""
        with self._load_lock:
            if self._model is not None and self._tokenizer is not None and self._device is not None:
                return self._tokenizer, self._model, self._device
            try:
                import torch
                from transformers import (
                    AutoModelForCausalLM,
                    AutoTokenizer,
                )
            except ImportError as exc:
                raise ModelInferenceRuntimeError(
                    "local Transformers inference requires the optional dependencies. "
                    "Run `uv sync --extra local-transformers`."
                ) from exc

            device = self._resolve_device(torch)
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    local_files_only=True,
                    trust_remote_code=False,
                )  # type: ignore[no-untyped-call]
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    local_files_only=True,
                    trust_remote_code=False,
                    torch_dtype=self.torch_dtype,
                )
                model.to(device)  # type: ignore[arg-type]
                model.eval()  # type: ignore[no-untyped-call]
            except OSError as exc:
                raise ModelInferenceRuntimeError(
                    f"could not load local model from {self.model_path}; verify that the "
                    "checkpoint directory includes config, tokenizer, and all weight files"
                ) from exc
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            return tokenizer, model, device

    def _resolve_device(self, torch: Any) -> str:
        """Choose a supported local device, favoring Apple Silicon on macOS."""
        if self.requested_device != "auto":
            return self.requested_device
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
