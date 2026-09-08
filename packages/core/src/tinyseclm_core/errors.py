"""Define expected domain failures shared across package boundaries.

The exception hierarchy distinguishes invalid datasets and model outputs from
unexpected programming errors. CLI and HTTP boundaries use it to produce
actionable messages without catching unrelated failures too broadly.
"""


class TinySecLMError(Exception):
    """Base class for expected, user-actionable TinySecLM domain failures.

    Package code raises subclasses of this exception when an external dataset,
    model response, or other boundary input cannot be handled safely. Command
    and API entry points can catch the common base type when they need to turn a
    domain failure into a concise CLI or HTTP error without hiding programming
    errors such as ``TypeError`` or ``AttributeError``.
    """


class DatasetValidationError(TinySecLMError):
    """Indicate that dataset input cannot satisfy the canonical contract.

    Canonical JSONL readers and dataset validation boundaries raise this error
    when a record is malformed or violates a required invariant. It carries a
    human-readable message, usually including the source path and line number,
    so CLI users can locate and repair the offending data rather than silently
    excluding it from training or evaluation.
    """


class ModelOutputError(TinySecLMError):
    """Indicate that raw model output is not a valid security assessment.

    The runtime-neutral parser raises this error when output is not recoverable
    JSON or fails ``SecurityAssessment`` validation. Inference and evaluation
    use the distinction to record parse failures, produce safe API errors, and
    preserve the original model output for later error analysis.
    """


class ModelInferenceRuntimeError(TinySecLMError):
    """Indicate that a configured inference runtime cannot load or execute safely.

    Backends raise this error for expected local-runtime failures such as missing
    optional dependencies or an incomplete checkpoint.  Application boundaries
    can return a sanitized backend failure without exposing a traceback or
    accidentally treating a programming defect as an expected model failure.
    """
