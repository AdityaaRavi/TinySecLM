"""Small explicit dataset adapter contract."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from tinyseclm_core.schemas import CanonicalSecurityExample
from tinyseclm_core.taxonomy import TaskType


@dataclass(frozen=True)
class AdapterMetadata:
    """Dataset-level discovery and licensing metadata."""

    name: str
    version: str
    license_id: str | None
    source_url: str | None
    supported_tasks: tuple[TaskType, ...]
    redistribution_permitted: bool | None


@dataclass
class ConversionReport:
    """Results and explicit skip reasons from an adapter conversion."""

    records: list[CanonicalSecurityExample] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)


class DatasetAdapter(Protocol):
    """Contract implemented by each native dataset boundary."""

    metadata: AdapterMetadata

    def load_native(self) -> Iterable[Mapping[str, Any]]:
        """Load native records without exposing them downstream."""
        ...

    def convert_record(self, record: Mapping[str, Any]) -> CanonicalSecurityExample:
        """Convert exactly one native record or raise an actionable error."""
        ...

    def convert(self) -> ConversionReport:
        """Convert all records while reporting every skipped record."""
        ...
