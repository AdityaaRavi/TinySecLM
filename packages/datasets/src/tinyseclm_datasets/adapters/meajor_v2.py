"""Adapt the local MeAJOR v2.0 Parquet release to canonical examples.

MeAJOR does not publish train, validation, and test partitions. This adapter
therefore assigns one deterministic split per normalized email-content hash,
which keeps exact duplicate messages in the same partition and makes the
assignment reproducible for the verified source file.
"""

import hashlib
import os
import re
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, ClassVar

from tinyseclm_core.schemas import CanonicalSecurityExample, DatasetProvenance, Message
from tinyseclm_core.taxonomy import DatasetSplit, SecurityLabel, SecurityTaskType
from tinyseclm_datasets.base import DatasetAdapterMetadata, DatasetConversionReport

_NAMESPACE = uuid.UUID("a3a9d7f7-1464-4e75-8f6d-a1e75ac9e396")
_DEFAULT_SOURCE = Path("data/raw/meajor_cleaned_preprocessed.parquet.gzip")
_ENVIRONMENT_SOURCE_PATH = "TINYSEC_MEAJOR_SOURCE_PATH"
_ENVIRONMENT_SPLIT_SALT = "TINYSEC_MEAJOR_SPLIT_SALT"
_DEFAULT_SPLIT_SALT = "meajor-v2-content-hash-v1"
_SOURCE_URL = "https://doi.org/10.5281/zenodo.18471483"
_SOURCE_VERSION = "2.0"
_SOURCE_SHA256 = "5a9de6c207634f068928ed0cc68d78ee2fd594ed9a587daf4048974c95715c1a"


class MeajorV2DatasetAdapter:
    """Convert the anonymized MeAJOR v2.0 Parquet dataset without label leakage.

    Set ``TINYSEC_MEAJOR_SOURCE_PATH`` to the local Parquet file, or pass
    ``source`` directly when using the adapter as a library. Native labels map
    exactly as documented (``0`` to benign and ``1`` to phishing). The adapter
    creates 80/10/10 train/validation/test partitions from a content hash; the
    native label is not used to select a partition.
    """

    metadata = DatasetAdapterMetadata(
        name="meajor-v2",
        version=_SOURCE_VERSION,
        license_id="CC-BY-4.0",
        source_url=_SOURCE_URL,
        supported_tasks=(SecurityTaskType.BINARY_PHISHING_DETECTION,),
        redistribution_permitted=True,
    )
    label_map: ClassVar[dict[float, SecurityLabel]] = {
        0.0: SecurityLabel.BENIGN,
        1.0: SecurityLabel.PHISHING,
    }

    def __init__(self, source: Path | None = None, split_salt: str | None = None) -> None:
        configured_source = os.environ.get(_ENVIRONMENT_SOURCE_PATH)
        configured_split_salt = os.environ.get(_ENVIRONMENT_SPLIT_SALT)
        self.source = source or (Path(configured_source) if configured_source else _DEFAULT_SOURCE)
        self.split_salt = split_salt or configured_split_salt or _DEFAULT_SPLIT_SALT
        if not self.split_salt.strip():
            raise ValueError("MeAJOR split salt must not be empty")

    def load_native(self) -> Iterable[Mapping[str, Any]]:
        """Yield native rows from local Parquet while retaining their source row numbers."""
        if not self.source.is_file():
            raise FileNotFoundError(
                f"MeAJOR source file not found at {self.source}; set {_ENVIRONMENT_SOURCE_PATH} "
                "to meajor_cleaned_preprocessed.parquet.gzip"
            )
        try:
            import pyarrow.parquet as parquet  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("MeAJOR conversion requires the pyarrow dependency") from exc
        parquet_file = parquet.ParquetFile(self.source)
        source_row_index = 0
        for row_group in range(parquet_file.num_row_groups):
            table = parquet_file.read_row_group(row_group)
            for row in table.to_pylist():
                source_row_index += 1
                yield {**row, "_source_row_index": source_row_index}

    def convert_record(self, record: Mapping[str, Any]) -> CanonicalSecurityExample:
        """Map one source row to the canonical binary phishing contract."""
        source_row_index = self._source_row_index(record)
        native_label = self._native_label(record.get("label"))
        text = self._render_message(record)
        if not text:
            raise ValueError("email has neither a subject nor a body")
        content_hash = self._content_hash(text)
        split = self._split_for_content_hash(content_hash)
        source = self._text_value(record.get("source"))
        language = self._text_value(record.get("language"))
        return CanonicalSecurityExample(
            example_id=f"meajor-v2-{uuid.uuid5(_NAMESPACE, str(source_row_index))}",
            messages=[Message(role="sender", text=text)],
            task=SecurityTaskType.BINARY_PHISHING_DETECTION,
            label=self.label_map[native_label],
            native_label=str(int(native_label)),
            split=split,
            provenance=DatasetProvenance(
                source_dataset=self.metadata.name,
                source_version=self.metadata.version,
                source_record_id=f"row-{source_row_index}",
                license_id=self.metadata.license_id,
                source_url=self.metadata.source_url,
                synthetic=False,
                transformations=[
                    "rendered anonymized native email fields into one message",
                    "mapped documented binary label",
                    "assigned split from salted normalized content SHA-256 (80/10/10)",
                ],
                attribution=(
                    "Cardoso, Vitorino, Mendes, Maia, and Praça, MeAJOR v2.0 (2026), CC-BY-4.0."
                ),
                redistribution_permitted=True,
            ),
            metadata={
                "content_sha256": content_hash,
                "split_protocol": "salted-normalized-content-sha256-v1",
                "split_salt_id": self.split_salt,
                "native_source": source,
                "native_language": language,
                "source_file_sha256": _SOURCE_SHA256,
            },
        )

    def convert(self) -> DatasetConversionReport:
        """Convert every valid local row and report every malformed row explicitly."""
        report = DatasetConversionReport()
        for index, record in enumerate(self.load_native(), start=1):
            try:
                report.records.append(self.convert_record(record))
            except (KeyError, TypeError, ValueError) as exc:
                report.skipped.append(
                    {
                        "source_record_id": f"row-{record.get('_source_row_index', index)}",
                        "reason": str(exc),
                    }
                )
        return report

    @staticmethod
    def _source_row_index(record: Mapping[str, Any]) -> int:
        value = record.get("_source_row_index")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("source row index must be a positive integer")
        return value

    def _native_label(self, value: object) -> float:
        if isinstance(value, bool):
            raise ValueError(f"unknown MeAJOR label: {value!r}")
        if not isinstance(value, (float, int, str)):
            raise ValueError(f"unknown MeAJOR label: {value!r}")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unknown MeAJOR label: {value!r}") from exc
        if numeric_value not in self.label_map:
            raise ValueError(f"unknown MeAJOR label: {value!r}")
        return numeric_value

    @classmethod
    def _render_message(cls, record: Mapping[str, Any]) -> str:
        """Serialize semantic email fields while excluding labels and engineered features."""
        sections = [
            ("From domain", cls._text_value(record.get("sender_domain"))),
            ("To domain", cls._text_value(record.get("receiver_domain"))),
            ("Date", cls._text_value(record.get("date"))),
            ("Subject", cls._text_value(record.get("subject"))),
            ("Body", cls._text_value(record.get("body"))),
            ("URLs", cls._text_value(record.get("urls"))),
            ("Attachment types", cls._text_value(record.get("attachment_types"))),
        ]
        return "\n\n".join(f"{name}:\n{value}" for name, value in sections if value).strip()

    @staticmethod
    def _text_value(value: object) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        return "" if text.casefold() == "nan" else text

    @staticmethod
    def _content_hash(text: str) -> str:
        normalized = re.sub(r"\s+", " ", text.strip().casefold())
        return hashlib.sha256(normalized.encode()).hexdigest()

    def _split_for_content_hash(self, content_hash: str) -> DatasetSplit:
        salted_hash = hashlib.sha256(f"{self.split_salt}\0{content_hash}".encode()).hexdigest()
        bucket = int(salted_hash[:8], 16) % 100
        if bucket < 80:
            return DatasetSplit.TRAIN
        if bucket < 90:
            return DatasetSplit.VALIDATION
        return DatasetSplit.TEST
