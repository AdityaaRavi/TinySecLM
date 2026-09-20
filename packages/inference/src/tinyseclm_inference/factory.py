"""Create the configured ``SecurityModelInferenceInterface`` implementation.

``SecurityModelInferenceConfig`` describes runtime inputs and ``create_model`` maps a small
reviewed set of backend names to classes in the ``inference_model`` subpackage.
The resulting object performs inference for the API or CLI; it is not an input
schema, output schema, model weight loader, or model-server process.
"""

from dataclasses import dataclass
from pathlib import Path

from tinyseclm_inference.inference_model import (
    DeterministicMockSecurityModelInference,
    LocalTransformersSecurityModelInference,
    MlxSecurityModelInference,
    OpenAICompatibleChatCompletionsInference,
)
from tinyseclm_inference.protocol import SecurityModelInferenceInterface


@dataclass(frozen=True)
class SecurityModelInferenceConfig:
    """Inputs used to select a ``SecurityModelInferenceInterface`` implementation.

    API settings and the inference CLI populate this immutable value before
    calling ``create_model``. It stores the selected backend and model name plus
    OpenAI-compatible connection, authentication, timeout, decoding options, and
    local Transformers checkpoint options.
    The factory ignores fields that are irrelevant to the mock backend, keeping
    backend selection explicit without introducing a plugin framework.
    """

    backend: str = "mock"
    model_name: str = "mock-security-model"
    base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    timeout_seconds: float = 30.0
    temperature: float = 0.0
    max_output_tokens: int = 128
    local_model_path: Path | None = None
    local_device: str = "auto"
    local_torch_dtype: str = "auto"
    mlx_adapter_path: Path | None = None


def create_model(config: SecurityModelInferenceConfig) -> SecurityModelInferenceInterface:
    """Return the selected concrete inference implementation."""
    if config.backend == "mock":
        return DeterministicMockSecurityModelInference(model_name=config.model_name)
    if config.backend == "openai-compatible":
        return OpenAICompatibleChatCompletionsInference(
            base_url=config.base_url,
            model_name=config.model_name,
            api_key=config.api_key,
            timeout_seconds=config.timeout_seconds,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
    if config.backend == "local-transformers":
        if config.local_model_path is None:
            raise ValueError(
                "local-transformers backend requires local_model_path "
                "(set TINYSEC_LOCAL_MODEL_PATH)"
            )
        return LocalTransformersSecurityModelInference(
            model_path=config.local_model_path,
            model_name=config.model_name,
            device=config.local_device,
            torch_dtype=config.local_torch_dtype,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
    if config.backend == "local-mlx":
        if config.local_model_path is None:
            raise ValueError(
                "local-mlx backend requires local_model_path (set TINYSEC_LOCAL_MODEL_PATH)"
            )
        return MlxSecurityModelInference(
            model_path=config.local_model_path,
            adapter_path=config.mlx_adapter_path,
            model_name=config.model_name,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
    raise ValueError(
        "unsupported backend; choose 'mock', 'openai-compatible', 'local-transformers', or "
        "'local-mlx'"
    )
