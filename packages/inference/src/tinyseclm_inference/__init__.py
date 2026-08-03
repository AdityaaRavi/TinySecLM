"""Expose TinySecLM's stable inference protocol and backend construction API.

Consumers depend on ``SecurityModelInferenceInterface`` and ``create_model`` rather than importing
a particular runtime. Provider-specific configuration and transport remain
isolated inside backend modules.
"""

from tinyseclm_inference.factory import SecurityModelInferenceConfig, create_model
from tinyseclm_inference.protocol import SecurityModelInferenceInterface

__all__ = ["SecurityModelInferenceConfig", "SecurityModelInferenceInterface", "create_model"]
