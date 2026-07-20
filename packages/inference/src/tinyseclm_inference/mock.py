"""Deterministic, clearly labeled mock backend for offline use."""

import json
import time

from tinyseclm_core.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    EvidenceSpan,
    ModelMetadata,
    SecurityAssessment,
)
from tinyseclm_core.taxonomy import SecurityLabel


class MockSecurityModel:
    """Keyword fixture behavior; this is not a trained or production model."""

    backend_name = "mock"

    def __init__(self, model_name: str = "mock-security-model") -> None:
        self.model_name = model_name

    async def analyze(self, request: AnalysisRequest) -> AnalysisResponse:
        """Return deterministic fixture-oriented predictions."""
        started = time.perf_counter()
        suspicious = (
            "verify",
            "verification code",
            "password",
            "gift card",
            "locked",
            "reply with the codes",
            "urgent",
        )
        evidence: list[EvidenceSpan] = []
        matched_tactics: list[str] = []
        for index, message in enumerate(request.messages):
            lowered = message.text.casefold()
            for phrase in suspicious:
                start = lowered.find(phrase)
                if start >= 0:
                    quote = message.text[start : start + len(phrase)]
                    tactic = "suspicious_request"
                    evidence.append(
                        EvidenceSpan(
                            message_index=index,
                            quoted_text=quote,
                            tactic=tactic,
                            start=start,
                            end=start + len(phrase),
                        )
                    )
                    matched_tactics.append(tactic)
                    break
        phishing = bool(evidence)
        label = SecurityLabel.PHISHING if phishing else SecurityLabel.BENIGN
        risk_score = 0.92 if phishing else 0.08
        raw_output = json.dumps({"label": label.value, "risk_score": risk_score})
        latency_ms = (time.perf_counter() - started) * 1000
        assessment = SecurityAssessment(
            label=label,
            risk_score=risk_score,
            tactics=sorted(set(matched_tactics)),
            evidence=evidence,
            recommended_action=(
                "Do not reply or follow links; verify through a trusted channel."
                if phishing
                else "No specific phishing indicators detected; remain cautious."
            ),
            model_metadata=ModelMetadata(
                backend=self.backend_name,
                model_name=self.model_name,
                model_revision="fixture-v1",
                latency_ms=latency_ms,
                raw_output=raw_output,
                parsing_warnings=["mock backend: deterministic heuristics, not a trained model"],
            ),
        )
        return AnalysisResponse(
            assessment=assessment,
            request_id=request.request_id,
            warnings=["This response was produced by the mock backend."],
        )
