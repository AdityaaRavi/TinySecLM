"""Concrete model-execution implementations of the ``SecurityModel`` protocol.

This subpackage separates runnable inference adapters from the shared protocol,
factory, and command-line boundary. ``MockSecurityModel`` executes deterministic
fixture logic in-process, while ``OpenAICompatibleSecurityModel`` delegates
generation to an HTTP model server and converts its output to canonical schemas.
"""

from tinyseclm_inference.inference_model.mock import MockSecurityModel
from tinyseclm_inference.inference_model.openai_compatible import (
    OpenAICompatibleSecurityModel,
)

__all__ = ["MockSecurityModel", "OpenAICompatibleSecurityModel"]
