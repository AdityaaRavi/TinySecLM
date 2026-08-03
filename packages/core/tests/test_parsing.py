"""Specify accepted, recoverable, and rejected model-output shapes.

The tests protect the shared parsing behavior used by both inference and
evaluation, including raw-output preservation and explicit malformed-JSON
failures.
"""

import pytest

from tinyseclm_core.errors import ModelOutputError
from tinyseclm_core.parsing import parse_assessment


def test_parse_valid_assessment() -> None:
    parsed = parse_assessment('{"label":"phishing","risk_score":0.95}')
    assert parsed.assessment.label.value == "phishing"
    assert not parsed.warnings


def test_recover_json_from_code_fence() -> None:
    parsed = parse_assessment('```json\n{"label":"benign","risk_score":0.1}\n```')
    assert parsed.assessment.risk_score == 0.1
    assert parsed.warnings


def test_reject_malformed_output() -> None:
    with pytest.raises(ModelOutputError):
        parse_assessment("not json")
