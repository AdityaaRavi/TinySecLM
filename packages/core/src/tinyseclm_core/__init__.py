"""Present the stable, runtime-neutral public surface of TinySecLM core.

This module re-exports canonical data and API schemas plus structured-output
parsing helpers. Downstream packages import these contracts instead of defining
dataset-, runtime-, or UI-specific copies.
"""

from tinyseclm_core.parsing import ParsedAssessment, parse_assessment
from tinyseclm_core.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    CanonicalSecurityExample,
    DatasetProvenance,
    EvidenceSpan,
    Message,
    ModelMetadata,
    SecurityAssessment,
)

__all__ = [
    "AnalysisRequest",
    "AnalysisResponse",
    "CanonicalSecurityExample",
    "DatasetProvenance",
    "EvidenceSpan",
    "Message",
    "ModelMetadata",
    "ParsedAssessment",
    "SecurityAssessment",
    "parse_assessment",
]
