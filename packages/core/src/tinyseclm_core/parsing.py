"""Runtime-neutral structured model-output parsing."""

import json
from dataclasses import dataclass

from pydantic import ValidationError

from tinyseclm_core.errors import ModelOutputError
from tinyseclm_core.schemas import SecurityAssessment


@dataclass(frozen=True)
class ParsedAssessment:
    """A parsed assessment and any non-fatal recovery warnings."""

    assessment: SecurityAssessment
    warnings: tuple[str, ...] = ()


def parse_assessment(raw_output: str) -> ParsedAssessment:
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
    return ParsedAssessment(assessment=assessment, warnings=tuple(warnings))
