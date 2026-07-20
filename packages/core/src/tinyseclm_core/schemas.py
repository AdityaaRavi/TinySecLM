"""Canonical data, inference, and API contracts."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, TaskType


class StrictModel(BaseModel):
    """Base model that rejects unexpected external fields."""

    model_config = ConfigDict(extra="forbid")


class Message(StrictModel):
    """A message in a possibly multi-turn conversation."""

    role: Literal["sender", "recipient", "system", "unknown"]
    text: str = Field(min_length=1)


class DatasetProvenance(StrictModel):
    """Traceability and licensing information for one source record."""

    source_dataset: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    source_record_id: str = Field(min_length=1)
    license_id: str | None = None
    source_url: HttpUrl | None = None
    synthetic: bool = False
    transformations: list[str] = Field(default_factory=list)
    attribution: str | None = None
    redistribution_permitted: bool | None = None


class EvidenceSpan(StrictModel):
    """Quoted evidence supporting a prediction."""

    message_index: int = Field(ge=0)
    quoted_text: str = Field(min_length=1)
    tactic: str = Field(min_length=1)
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_offsets(self) -> "EvidenceSpan":
        """Require complete and ordered optional offsets."""
        if (self.start is None) != (self.end is None):
            raise ValueError("evidence start and end must be provided together")
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError("evidence end must be greater than start")
        return self


class CanonicalSecurityExample(StrictModel):
    """Runtime-independent security benchmark or training record."""

    schema_version: str = "1.0"
    example_id: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=1)
    task: TaskType
    label: SecurityLabel
    native_label: str | None = None
    split: DatasetSplit
    provenance: DatasetProvenance
    metadata: dict[str, Any] = Field(default_factory=dict)
    tactics: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence(self) -> "CanonicalSecurityExample":
        """Ensure evidence points into messages and matches optional offsets."""
        for span in self.evidence:
            if span.message_index >= len(self.messages):
                raise ValueError("evidence message_index is out of range")
            text = self.messages[span.message_index].text
            if span.quoted_text not in text:
                raise ValueError("evidence quoted_text is not present in the message")
            if (
                span.start is not None
                and span.end is not None
                and text[span.start : span.end] != span.quoted_text
            ):
                raise ValueError("evidence offsets do not match quoted_text")
        return self


class ModelMetadata(StrictModel):
    """Runtime and parsing metadata attached to an assessment."""

    backend: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    quantization: str | None = None
    latency_ms: float | None = Field(default=None, ge=0)
    input_token_count: int | None = Field(default=None, ge=0)
    output_token_count: int | None = Field(default=None, ge=0)
    raw_output: str | None = None
    parsing_warnings: list[str] = Field(default_factory=list)


class SecurityAssessment(StrictModel):
    """Canonical model-facing security assessment."""

    label: SecurityLabel
    risk_score: float = Field(ge=0, le=1)
    tactics: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    recommended_action: str | None = None
    model_metadata: ModelMetadata | None = None


class AnalysisRequest(StrictModel):
    """Stable request accepted by inference backends and the HTTP API."""

    messages: list[Message] = Field(min_length=1)
    request_id: str | None = Field(default=None, max_length=128)


class AnalysisResponse(StrictModel):
    """Stable inference response contract."""

    assessment: SecurityAssessment
    request_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
