"""Select safe dataset splits and write reproducible SFT JSONL records.

Preparation rejects test examples unless the caller passes the deliberately
named dangerous override, converts selected canonical examples through the
requested format, and writes one serialized training record per line.
"""

import json
from collections.abc import Sequence
from pathlib import Path

from tinyseclm_core.prompts import VersionedSecurityPromptTemplate
from tinyseclm_core.schemas import CanonicalSecurityExample
from tinyseclm_core.taxonomy import DatasetSplit
from tinyseclm_training.formats import TrainingFormat, to_training_record


def prepare_records(
    examples: Sequence[CanonicalSecurityExample],
    prompt: VersionedSecurityPromptTemplate,
    output_format: TrainingFormat,
    splits: set[DatasetSplit],
    *,
    allow_test_split_for_training: bool = False,
) -> list[dict[str, object]]:
    """Prepare selected splits, refusing protected test data by default."""
    if DatasetSplit.TEST in splits and not allow_test_split_for_training:
        raise ValueError(
            "refusing to prepare test records; pass --dangerously-allow-test-split-for-training "
            "only for an explicitly justified non-training export"
        )
    selected = [example for example in examples if example.split in splits]
    return [dict(to_training_record(example, prompt, output_format)) for example in selected]


def write_training_jsonl(path: Path, records: Sequence[dict[str, object]]) -> None:
    """Write deterministic SFT JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
