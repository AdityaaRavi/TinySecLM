"""Canonical data, inference, and API contracts.

These models are the shared language of TinySecLM. Dataset adapters convert
source-specific records into them; training and evaluation consume them;
inference backends return them; and the HTTP API exposes them. Keeping these
contracts runtime- and dataset-independent prevents source or model-provider
details from leaking into the rest of the repository.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, SecurityTaskType


class StrictSchemaBase(BaseModel):
    """Internal base class for TinySecLM's externally supplied data.

    All canonical models inherit from this class so misspelled, obsolete, or
    unsupported fields fail validation instead of being silently ignored. It
    is a validation policy, not a domain object that callers instantiate.
    """

    model_config = ConfigDict(extra="forbid")


class Message(StrictSchemaBase):
    """One message in the content being analyzed.

    A list of messages can represent either a single suspicious message or a
    multi-turn conversation. Dataset records, inference requests, prompts, and
    API clients all use this model. ``role`` describes the participant's role
    in the analyzed conversation, not an OpenAI- or Hugging Face-specific chat
    role. ``text`` stores the original untrusted message content.
    """

    role: Literal["sender", "recipient", "system", "unknown"]
    text: str = Field(min_length=1)


class DatasetProvenance(StrictSchemaBase):
    """Traceability, licensing, and transformation history for an example.

    Every canonical dataset example carries this model so a researcher can
    identify the exact source record and decide whether it may be redistributed
    or used in an experiment. It stores the source dataset name and version,
    native record ID, optional license and URL, whether the record is synthetic,
    every material transformation applied during conversion, optional citation
    text, and the known redistribution status.
    """

    source_dataset: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    source_record_id: str = Field(min_length=1)
    license_id: str | None = None
    source_url: HttpUrl | None = None
    synthetic: bool = False
    transformations: list[str] = Field(default_factory=list)
    attribution: str | None = None
    redistribution_permitted: bool | None = None


class EvidenceSpan(StrictSchemaBase):
    """An exact passage that supports a label or model assessment.

    Evidence is used by canonical examples, inference responses, evaluations,
    and UIs that highlight suspicious text. ``message_index`` selects a message
    from the surrounding message list. ``quoted_text`` stores the exact passage,
    and ``tactic`` explains what behavior it demonstrates. Optional ``start``
    and ``end`` offsets locate the quote within that message; when supplied,
    both offsets are required and are validated against the stored quote.
    """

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


class CanonicalSecurityExample(StrictSchemaBase):
    """The central, source-independent dataset record used by TinySecLM.

    Dataset adapters produce this model, and validation, SFT preparation, and
    evaluation consume it. It stores a stable global ID; one or more messages;
    the canonical task and expected label; the optional source-native label;
    the protected train, validation, or test split; complete provenance; and
    optional task-specific metadata, tactic labels, and supporting evidence.
    ``schema_version`` identifies the canonical contract version so persisted
    JSONL can be interpreted after the schema evolves.
    """

    schema_version: str = "1.0"
    example_id: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=1)
    task: SecurityTaskType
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


class InferenceModelMetadata(StrictSchemaBase):
    """Operational details about how a model assessment was produced.

    Inference backends attach this model to ``SecurityAssessment`` so responses
    and experiment artifacts remain auditable. It stores the backend and model
    identifiers, optional model revision and quantization description, measured
    latency, optional token counts, the unmodified raw model output, and any
    non-fatal warnings generated while parsing that output. Secrets and message
    contents other than the model's raw response do not belong here.
    """

    backend: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    quantization: str | None = None
    latency_ms: float | None = Field(default=None, ge=0)
    input_token_count: int | None = Field(default=None, ge=0)
    output_token_count: int | None = Field(default=None, ge=0)
    raw_output: str | None = None
    parsing_warnings: list[str] = Field(default_factory=list)


class SecurityAssessment(StrictSchemaBase):
    """A parsed, runtime-independent assessment of analyzed messages.

    Model backends return this model after converting provider-specific output
    into TinySecLM's stable contract. It stores the canonical verdict and a
    bounded risk score, plus optional detected tactics, quoted evidence,
    recommended user action, and model-generation metadata. For the initial
    binary benchmark only ``label`` and ``risk_score`` are semantically required;
    the remaining fields support richer models and user interfaces.
    """

    label: SecurityLabel
    risk_score: float = Field(ge=0, le=1)
    tactics: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    recommended_action: str | None = None
    model_metadata: InferenceModelMetadata | None = None


class SecurityAnalysisRequest(StrictSchemaBase):
    """Stable input accepted by inference backends and ``POST /v1/analyze``.

    API clients construct this model without knowing which model runtime is
    active. ``messages`` contains the untrusted single-message or multi-turn
    content to analyze. ``request_id`` is an optional caller-supplied correlation
    identifier for tracing; the API creates one when it is omitted.
    """

    messages: list[Message] = Field(min_length=1)
    request_id: str | None = Field(default=None, max_length=128)


class SecurityAnalysisResponse(StrictSchemaBase):
    """Stable response envelope returned by inference and the HTTP API.

    The envelope stores the parsed canonical ``assessment``, echoes the request
    correlation ID when available, and carries non-sensitive response-level
    warnings such as mock-backend notices or parsing recovery messages. Model-
    specific operational details remain inside ``assessment.model_metadata``.
    """

    assessment: SecurityAssessment
    request_id: str | None = None
    warnings: list[str] = Field(default_factory=list)


class EvaluationExperimentMetrics(StrictSchemaBase):
    """Comparable held-out classification and runtime metrics for one completed run."""

    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    false_positive_rate: float = Field(ge=0, le=1)
    valid_structured_output_rate: float = Field(ge=0, le=1)
    average_latency_ms: float | None = Field(default=None, ge=0)
    total_records: int = Field(ge=0)


class EvaluationExperimentSummary(StrictSchemaBase):
    """Non-sensitive inventory row for a completed, reproducible model evaluation."""

    run_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    adapter_label: str | None = None
    dataset: str | None = None
    dataset_version: str | None = None
    dataset_split: str | None = None
    completed_at: str | None = None
    metrics: EvaluationExperimentMetrics
