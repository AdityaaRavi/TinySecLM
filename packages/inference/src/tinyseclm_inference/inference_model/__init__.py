"""Concrete implementations of ``SecurityModelInferenceInterface``.

This subpackage separates runnable inference adapters from the shared protocol,
factory, and command-line boundary. It includes a deterministic fixture backend,
an HTTP adapter, and a local Transformers adapter for a Qwen checkpoint.
"""

from tinyseclm_inference.inference_model.local_mlx import MlxSecurityModelInference
from tinyseclm_inference.inference_model.local_transformers import (
    LocalTransformersSecurityModelInference,
)
from tinyseclm_inference.inference_model.mock import DeterministicMockSecurityModelInference
from tinyseclm_inference.inference_model.openai_compatible import (
    OpenAICompatibleChatCompletionsInference,
)

__all__ = [
    "DeterministicMockSecurityModelInference",
    "LocalTransformersSecurityModelInference",
    "MlxSecurityModelInference",
    "OpenAICompatibleChatCompletionsInference",
]
