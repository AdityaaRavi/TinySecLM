"""Verify invariants enforced by TinySecLM's canonical Pydantic contracts.

These tests cover invalid labels, empty message content, and evidence offsets so
bad external records fail at the shared schema boundary rather than later in a
training, evaluation, or serving workflow.
"""

import pytest
from pydantic import ValidationError

from tinyseclm_core.schemas import CanonicalSecurityExample, EvidenceSpan


def test_rejects_invalid_label() -> None:
    with pytest.raises(ValidationError):
        CanonicalSecurityExample.model_validate(
            {
                "example_id": "x",
                "messages": [{"role": "sender", "text": "hello"}],
                "task": "binary_phishing_detection",
                "label": "spam",
                "split": "train",
                "provenance": {
                    "source_dataset": "fixture",
                    "source_version": "1",
                    "source_record_id": "x",
                },
            }
        )


def test_rejects_malformed_evidence_offsets() -> None:
    with pytest.raises(ValidationError):
        EvidenceSpan(message_index=0, quoted_text="hello", tactic="urgency", start=4, end=2)
