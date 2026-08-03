"""Expose TinySecLM's stable inference protocol and backend construction API.

Consumers depend on ``SecurityModel`` and ``create_model`` rather than importing
a particular runtime. Provider-specific configuration and transport remain
isolated inside backend modules.
"""

from tinyseclm_inference.factory import BackendConfig, create_model
from tinyseclm_inference.protocol import SecurityModel

__all__ = ["BackendConfig", "SecurityModel", "create_model"]
