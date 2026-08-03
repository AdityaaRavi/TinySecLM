"""Convert repository-owned fixture records into canonical security examples.

The adapter supplies a deterministic, offline implementation of the complete
dataset contract for tests, demos, and contributor onboarding. It performs
explicit label mapping, provenance capture, evidence conversion, deterministic
ID generation, and transparent skipped-record reporting.
"""

import json
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, ClassVar

from tinyseclm_core.schemas import (
    CanonicalSecurityExample,
    DatasetProvenance,
    EvidenceSpan,
    Message,
)
from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, SecurityTaskType
from tinyseclm_datasets.base import DatasetAdapterMetadata, DatasetConversionReport

_NAMESPACE = uuid.UUID("d331d345-1128-49d1-86e8-e249e9d92a2f")


class FixtureDatasetAdapter:
    """Offline adapter for TinySecLM's repository-authored synthetic records.

    Tests, examples, and ``make demo`` use this adapter to exercise the complete
    dataset pipeline without downloading a public corpus. It reads the small
    native JSONL fixture, explicitly maps ``safe`` and ``phish`` labels, creates
    deterministic UUIDv5 example IDs, and attaches synthetic CC0 provenance and
    optional evidence spans. It is plumbing validation, not a real benchmark or
    a source of useful model-training data.
    """

    metadata = DatasetAdapterMetadata(
        name="fixture",
        version="1.0",
        license_id="CC0-1.0",
        source_url=None,
        supported_tasks=(SecurityTaskType.BINARY_PHISHING_DETECTION,),
        redistribution_permitted=True,
    )
    label_map: ClassVar[dict[str, SecurityLabel]] = {
        "safe": SecurityLabel.BENIGN,
        "phish": SecurityLabel.PHISHING,
    }

    def __init__(self, source: Path | None = None) -> None:
        self.source = source or Path("data/examples/fixture_native.jsonl")

    def load_native(self) -> Iterable[Mapping[str, Any]]:
        """Load the small repository fixture."""
        with self.source.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    value: dict[str, Any] = json.loads(line)
                    yield value

    def convert_record(self, record: Mapping[str, Any]) -> CanonicalSecurityExample:
        """Map one fixture record without silently remapping unknown labels."""
        native_id = str(record["id"])
        native_label = str(record["label"])
        try:
            label = self.label_map[native_label]
        except KeyError as exc:
            raise ValueError(f"unknown fixture label: {native_label!r}") from exc
        text = str(record["text"]).strip()
        if not text:
            raise ValueError("text is empty")
        split = DatasetSplit(str(record["split"]))
        evidence: list[EvidenceSpan] = []
        quoted = record.get("evidence")
        if quoted:
            quote = str(quoted)
            start = text.index(quote)
            evidence.append(
                EvidenceSpan(
                    message_index=0,
                    quoted_text=quote,
                    tactic=str(record.get("tactic", "unknown")),
                    start=start,
                    end=start + len(quote),
                )
            )
        return CanonicalSecurityExample(
            example_id=f"fixture-{uuid.uuid5(_NAMESPACE, native_id)}",
            messages=[Message(role="sender", text=text)],
            task=SecurityTaskType.BINARY_PHISHING_DETECTION,
            label=label,
            native_label=native_label,
            split=split,
            provenance=DatasetProvenance(
                source_dataset=self.metadata.name,
                source_version=self.metadata.version,
                source_record_id=native_id,
                license_id=self.metadata.license_id,
                synthetic=True,
                transformations=["trimmed surrounding whitespace", "mapped fixture label"],
                attribution="Repository-authored TinySecLM demo fixture.",
                redistribution_permitted=True,
            ),
            tactics=[str(record["tactic"])] if record.get("tactic") else [],
            evidence=evidence,
        )

    def convert(self) -> DatasetConversionReport:
        """Convert all records and preserve explicit skip reasons."""
        report = DatasetConversionReport()
        for index, record in enumerate(self.load_native(), start=1):
            try:
                report.records.append(self.convert_record(record))
            except (KeyError, TypeError, ValueError) as exc:
                report.skipped.append(
                    {"source_record_id": str(record.get("id", index)), "reason": str(exc)}
                )
        return report
