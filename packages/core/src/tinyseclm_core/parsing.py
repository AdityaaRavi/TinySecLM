"""Turn untrusted model text into a canonical security assessment.

The parser accepts exact JSON and a deliberately narrow fenced-JSON recovery
case, validates the result with Pydantic, retains the raw output, and surfaces
warnings or typed errors. Inference and evaluation share this implementation so
structured-output validity has one meaning throughout the repository.
"""

import json
from dataclasses import dataclass

from pydantic import ValidationError

from tinyseclm_core.errors import ModelOutputError
from tinyseclm_core.schemas import SecurityAssessment


@dataclass(frozen=True)
class ParsedSecurityAssessment:
    """Result of converting raw model text into the canonical assessment.

    Inference backends and Inspect scorers receive this immutable value from
    ``parse_assessment``. ``assessment`` stores the validated domain object that
    downstream code may trust. ``warnings`` records non-fatal recovery steps,
    such as removing a Markdown fence, so an otherwise valid prediction remains
    usable without concealing that the model violated the requested format.
    """

    assessment: SecurityAssessment
    warnings: tuple[str, ...] = ()


def parse_assessment(raw_output: str) -> ParsedSecurityAssessment:
    """Parse exact JSON, with narrow recovery for fenced or surrounding text."""
    text = raw_output.strip()
    warnings: list[str] = []
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
        warnings.append("removed Markdown code fence")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ModelOutputError("model output does not contain a JSON object") from None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ModelOutputError(f"model output contains malformed JSON: {exc.msg}") from exc
        warnings.append("extracted JSON object from surrounding text")
    if not isinstance(payload, dict):
        raise ModelOutputError("model output JSON must be an object")
    try:
        assessment = SecurityAssessment.model_validate(payload)
    except ValidationError as exc:
        raise ModelOutputError(f"model output violates assessment schema: {exc}") from exc
    return ParsedSecurityAssessment(assessment=assessment, warnings=tuple(warnings))
