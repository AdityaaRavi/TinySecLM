"""Define the minimal contract and result types for dataset conversion.

Adapters expose source metadata, load native mappings, and return canonical
examples plus every skipped record. The protocol keeps source-specific schemas
at the boundary without introducing dynamic plugins or a framework hierarchy.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from tinyseclm_core.schemas import CanonicalSecurityExample
from tinyseclm_core.taxonomy import SecurityTaskType


@dataclass(frozen=True)
class DatasetAdapterMetadata:
    """Static identity, licensing, and capability information for an adapter.

    The dataset registry and ``tinysec-data list`` use this immutable value to
    describe a source without loading its records. It stores the canonical
    adapter name, pinned source version, optional license identifier and source
    URL, the canonical tasks the adapter can produce, and the known permission
    to redistribute source-derived data. Record-specific provenance remains on
    each ``CanonicalSecurityExample`` rather than in this dataset-level summary.
    """

    name: str
    version: str
    license_id: str | None
    source_url: str | None
    supported_tasks: tuple[SecurityTaskType, ...]
    redistribution_permitted: bool | None


@dataclass
class DatasetConversionReport:
    """Complete outcome of converting one native dataset invocation.

    Dataset adapters return this mutable collection to the conversion CLI.
    ``records`` contains every successfully validated canonical example, while
    ``skipped`` contains a source-record identifier and human-readable reason for
    every record that could not be converted. Keeping both lists makes data loss
    visible and lets the CLI fail instead of silently training on a partial set.
    """

    records: list[CanonicalSecurityExample] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)


class DatasetAdapterInterface(Protocol):
    """Structural contract implemented at every native dataset boundary.

    A concrete adapter owns all knowledge of its source schema and label names.
    It advertises dataset metadata, loads native mappings, converts one mapping
    into a canonical example, and returns a report for the complete conversion.
    Downstream training, evaluation, and serving code depend only on canonical
    models and therefore never need to import or understand an adapter class.
    """

    metadata: DatasetAdapterMetadata

    def load_native(self) -> Iterable[Mapping[str, Any]]:
        """Load native records without exposing them downstream."""
        ...

    def convert_record(self, record: Mapping[str, Any]) -> CanonicalSecurityExample:
        """Convert exactly one native record or raise an actionable error."""
        ...

    def convert(self) -> DatasetConversionReport:
        """Convert all records while reporting every skipped record."""
        ...
