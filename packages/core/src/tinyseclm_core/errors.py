"""Shared domain errors."""


class TinySecLMError(Exception):
    """Base exception for actionable TinySecLM failures."""


class DatasetValidationError(TinySecLMError):
    """Raised when canonical records violate dataset invariants."""


class ModelOutputError(TinySecLMError):
    """Raised when a model response cannot be parsed safely."""
