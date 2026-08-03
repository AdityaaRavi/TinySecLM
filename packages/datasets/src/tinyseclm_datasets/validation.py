"""Validate dataset-wide invariants that one Pydantic row cannot enforce.

The module normalizes message content for hashing, detects duplicate IDs and
likely content reuse across protected splits, and computes canonical statistics.
Conversion and validation commands use the returned structured issues to fail
clearly instead of silently discarding unsafe data.
"""

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from tinyseclm_core.schemas import CanonicalSecurityExample


@dataclass(frozen=True)
class DatasetValidationIssue:
    """One cross-record problem found in an otherwise parseable dataset.

    ``validate_records`` creates these immutable values for duplicate IDs and
    likely split leakage. ``code`` is a stable machine-readable category,
    ``message`` explains the violation to a CLI user, and ``example_ids`` names
    every canonical record involved. The object deliberately reports problems
    rather than mutating or discarding the affected examples.
    """

    code: str
    message: str
    example_ids: tuple[str, ...]


def normalized_content_hash(example: CanonicalSecurityExample) -> str:
    """Hash normalized message content for likely leakage detection."""
    normalized = "\n".join(
        re.sub(r"\s+", " ", message.text.strip().casefold()) for message in example.messages
    )
    return hashlib.sha256(normalized.encode()).hexdigest()


def validate_records(records: Sequence[CanonicalSecurityExample]) -> list[DatasetValidationIssue]:
    """Return duplicate and split-leakage violations across valid records."""
    issues: list[DatasetValidationIssue] = []
    ids = Counter(record.example_id for record in records)
    for example_id, count in sorted(ids.items()):
        if count > 1:
            issues.append(
                DatasetValidationIssue(
                    "duplicate_id", f"example ID occurs {count} times", (example_id,)
                )
            )

    by_content: dict[str, list[CanonicalSecurityExample]] = defaultdict(list)
    for record in records:
        by_content[normalized_content_hash(record)].append(record)
    for matches in by_content.values():
        splits = {record.split for record in matches}
        if len(splits) > 1:
            ids_tuple = tuple(sorted(record.example_id for record in matches))
            issues.append(
                DatasetValidationIssue(
                    "split_leakage",
                    f"normalized content appears across splits: {sorted(splits)}",
                    ids_tuple,
                )
            )
    return issues


def dataset_stats(records: Sequence[CanonicalSecurityExample]) -> dict[str, object]:
    """Compute transparent counts for a canonical dataset."""
    return {
        "total": len(records),
        "by_split": dict(sorted(Counter(record.split.value for record in records).items())),
        "by_label": dict(sorted(Counter(record.label.value for record in records).items())),
        "by_task": dict(sorted(Counter(record.task.value for record in records).items())),
        "synthetic": sum(record.provenance.synthetic for record in records),
    }
