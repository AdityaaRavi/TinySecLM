"""Read and write canonical security examples as line-oriented JSON.

I/O functions validate each input row with the core Pydantic schema and attach
line numbers to actionable failures. Streaming writes keep serialization
deterministic while avoiding dataset-specific knowledge.
"""

import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from tinyseclm_core.errors import DatasetValidationError
from tinyseclm_core.schemas import CanonicalSecurityExample


def read_jsonl(path: Path) -> list[CanonicalSecurityExample]:
    """Read and validate canonical examples from JSONL."""
    records: list[CanonicalSecurityExample] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(CanonicalSecurityExample.model_validate_json(line))
            except ValidationError as exc:
                raise DatasetValidationError(f"{path}:{line_number}: {exc}") from exc
    return records


def write_jsonl(path: Path, records: Iterable[CanonicalSecurityExample]) -> None:
    """Write canonical records deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n")
