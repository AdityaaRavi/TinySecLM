"""Test deterministic fixture conversion and cross-record data safety checks.

The suite verifies canonical provenance, invalid source-record reporting,
duplicate identifiers, and normalized-content leakage across train, validation,
and test splits using only small repository-owned fixtures.
"""

from pathlib import Path

from tinyseclm_core.schemas import CanonicalSecurityExample
from tinyseclm_datasets.adapters.fixture_dataset import FixtureDatasetAdapter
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
