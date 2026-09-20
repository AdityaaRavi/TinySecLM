"""Test deterministic fixture conversion and cross-record data safety checks.

The suite verifies canonical provenance, invalid source-record reporting,
duplicate identifiers, and normalized-content leakage across train, validation,
and test splits using only small repository-owned fixtures.
"""

import json
from pathlib import Path

from tinyseclm_core.schemas import CanonicalSecurityExample
from tinyseclm_datasets.adapters.fixture_dataset import FixtureDatasetAdapter
from tinyseclm_datasets.adapters.meajor_v2 import MeajorV2DatasetAdapter
from tinyseclm_datasets.validation import validate_records


def test_fixture_conversion_is_deterministic() -> None:
    adapter = FixtureDatasetAdapter()
    first = adapter.convert()
    second = adapter.convert()
    assert not first.skipped
    assert [record.example_id for record in first.records] == [
        record.example_id for record in second.records
    ]
    assert first.records[0].provenance.license_id == "CC0-1.0"


def test_duplicate_id_detection() -> None:
    record = FixtureDatasetAdapter().convert().records[0]
    issues = validate_records([record, record])
    assert {issue.code for issue in issues} == {"duplicate_id"}


def test_split_leakage_detection() -> None:
    record = FixtureDatasetAdapter().convert().records[0]
    leaked = CanonicalSecurityExample.model_validate(
        {**record.model_dump(), "example_id": "leak", "split": "test"}
    )
    issues = validate_records([record, leaked])
    assert "split_leakage" in {issue.code for issue in issues}


def test_adapter_reports_invalid_record(tmp_path: Path) -> None:
    source = tmp_path / "bad.jsonl"
    source.write_text('{"id":"bad","split":"train","label":"mystery","text":"x"}\n')
    report = FixtureDatasetAdapter(source).convert()
    assert not report.records
    assert "unknown fixture label" in report.skipped[0]["reason"]


def test_meajor_conversion_is_deterministic_and_preserves_provenance() -> None:
    fixture = json.loads(Path("data/examples/meajor_native_fixture.json").read_text())
    adapter = MeajorV2DatasetAdapter()
    first = adapter.convert_record(fixture)
    second = adapter.convert_record(fixture)
    assert first.example_id == second.example_id
    assert first.split == second.split
    assert first.label.value == "benign"
    assert first.provenance.license_id == "CC-BY-4.0"
    assert first.provenance.redistribution_permitted is True
    assert "Project schedule update" in first.messages[0].text
    assert "label" not in first.messages[0].text.casefold()


def test_meajor_split_salt_is_deterministic_and_recorded() -> None:
    fixture = json.loads(Path("data/examples/meajor_native_fixture.json").read_text())
    first = MeajorV2DatasetAdapter(split_salt="meajor-first-lora-v1").convert_record(fixture)
    second = MeajorV2DatasetAdapter(split_salt="meajor-first-lora-v1").convert_record(fixture)
    assert first.split == second.split
    assert first.metadata["split_protocol"] == "salted-normalized-content-sha256-v1"
    assert first.metadata["split_salt_id"] == "meajor-first-lora-v1"


def test_meajor_adapter_reads_parquet_and_reports_unknown_labels(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    fixture = json.loads(Path("data/examples/meajor_native_fixture.json").read_text())
    invalid = {**fixture, "_source_row_index": 2, "label": 9}
    source = tmp_path / "meajor.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{k: v for k, v in row.items() if not k.startswith("_")} for row in [fixture, invalid]]
        ),
        source,
    )
    report = MeajorV2DatasetAdapter(source).convert()
    assert len(report.records) == 1
    assert report.records[0].provenance.source_record_id == "row-1"
    assert report.skipped == [{"source_record_id": "row-2", "reason": "unknown MeAJOR label: 9"}]
