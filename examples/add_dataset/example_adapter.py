"""Contributor-facing example of a complete TinySecLM dataset adapter.

The intentionally unregistered ``ExampleDatasetAdapter`` demonstrates explicit label
mapping, deterministic identifiers, provenance, and skipped-record reporting.
Contributors can copy this pattern without making the example runtime code.
"""

import uuid
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

from tinyseclm_core.schemas import CanonicalSecurityExample, DatasetProvenance, Message
from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, SecurityTaskType
from tinyseclm_datasets.base import DatasetAdapterMetadata, DatasetConversionReport

_NAMESPACE = uuid.UUID("f434684c-f209-4bff-b7e5-481084cbc943")


class ExampleDatasetAdapter:
    """Contributor template showing the required shape of a dataset adapter.

    This class is intentionally incomplete and is never registered or used by
    TinySecLM at runtime. A contributor copies its structure, replaces the
    placeholder metadata and loader with verified source facts, defines an
    explicit native-label mapping, and preserves deterministic IDs, provenance,
    and skip reasons. Its purpose is to demonstrate the adapter boundary without
    implying that the fictitious ``example`` dataset exists.
    """

    metadata = DatasetAdapterMetadata(
        name="example",
        version="replace-me",
        license_id=None,
        source_url=None,
        supported_tasks=(SecurityTaskType.BINARY_PHISHING_DETECTION,),
        redistribution_permitted=None,
    )
    label_map: ClassVar[dict[str, SecurityLabel]] = {
        "safe": SecurityLabel.BENIGN,
        "malicious": SecurityLabel.PHISHING,
    }

    def load_native(self) -> Iterable[Mapping[str, Any]]:
        """Load a pinned source; tests should inject small local records instead."""
        raise NotImplementedError

    def convert_record(self, record: Mapping[str, Any]) -> CanonicalSecurityExample:
        """Convert one native record with explicit labels and provenance."""
        native_id = str(record["id"])
        native_label = str(record["label"])
        if native_label not in self.label_map:
            raise ValueError(f"unknown label: {native_label!r}")
        return CanonicalSecurityExample(
            example_id=f"example-{uuid.uuid5(_NAMESPACE, native_id)}",
            messages=[Message(role="sender", text=str(record["text"]).strip())],
            task=SecurityTaskType.BINARY_PHISHING_DETECTION,
            label=self.label_map[native_label],
            native_label=native_label,
            split=DatasetSplit(str(record["split"])),
            provenance=DatasetProvenance(
                source_dataset=self.metadata.name,
                source_version=self.metadata.version,
                source_record_id=native_id,
                license_id=self.metadata.license_id,
                synthetic=False,
                transformations=["mapped native label"],
                redistribution_permitted=self.metadata.redistribution_permitted,
            ),
        )

    def convert(self) -> DatasetConversionReport:
        """Convert all records while making every skip visible."""
        report = DatasetConversionReport()
        for index, record in enumerate(self.load_native(), start=1):
            try:
                report.records.append(self.convert_record(record))
            except (KeyError, TypeError, ValueError) as exc:
                report.skipped.append(
                    {"source_record_id": str(record.get("id", index)), "reason": str(exc)}
                )
        return report
