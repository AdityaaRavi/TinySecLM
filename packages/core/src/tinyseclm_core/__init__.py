"""Present the stable, runtime-neutral public surface of TinySecLM core.

This module re-exports canonical data and API schemas plus structured-output
parsing helpers. Downstream packages import these contracts instead of defining
dataset-, runtime-, or UI-specific copies.
"""

from tinyseclm_core.parsing import ParsedSecurityAssessment, parse_assessment
from tinyseclm_core.schemas import (
    CanonicalSecurityExample,
    DatasetProvenance,
    EvidenceSpan,
    InferenceModelMetadata,
    Message,
    SecurityAnalysisRequest,
    SecurityAnalysisResponse,
    SecurityAssessment,
)

__all__ = [
    "CanonicalSecurityExample",
    "DatasetProvenance",
    "EvidenceSpan",
    "InferenceModelMetadata",
    "Message",
    "ParsedSecurityAssessment",
    "SecurityAnalysisRequest",
    "SecurityAnalysisResponse",
    "SecurityAssessment",
    "parse_assessment",
]
