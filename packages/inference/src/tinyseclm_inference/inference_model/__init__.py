"""Concrete implementations of ``SecurityModelInferenceInterface``.

This subpackage separates runnable inference adapters from the shared protocol,
factory, and command-line boundary. ``DeterministicMockSecurityModelInference``
executes deterministic fixture logic in-process, while
``OpenAICompatibleChatCompletionsInference`` delegates
generation to an HTTP model server and converts its output to canonical schemas.
"""

from tinyseclm_inference.inference_model.mock import DeterministicMockSecurityModelInference
from tinyseclm_inference.inference_model.openai_compatible import (
    OpenAICompatibleChatCompletionsInference,
)

__all__ = [
    "DeterministicMockSecurityModelInference",
    "OpenAICompatibleChatCompletionsInference",
]
