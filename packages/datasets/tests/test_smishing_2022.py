"""Offline SMS source fixtures for provenance, filtering and leakage checks."""

import pytest

from tinyseclm_datasets.adapters.smishing_2022 import convert_sms, sms_key, template_split


def test_source_mapping_and_provenance() -> None:
    rows = [("ham", "See you at lunch"), ("Smishing", "Example fraudulent request")]
    examples, skipped = convert_sms(rows, set())
    assert [example.label for example in examples] == ["benign", "phishing"]
    assert not sum(skipped.values())
    assert examples[1].native_label == "Smishing"
    assert examples[0].provenance.license_id == "CC-BY-4.0"
    assert not examples[0].provenance.synthetic
    reordered, _ = convert_sms(reversed(rows), set())
    assert examples[0].example_id == reordered[1].example_id


def test_conflicts_spam_and_overlap() -> None:
    rows = [
        ("ham", "A"),
        ("ham", " a "),
        ("spam", "B"),
        ("smishing", "b"),
        ("Spam", "C"),
        ("ham", "D"),
    ]
    examples, skipped = convert_sms(rows, {sms_key(" d ")})
    assert len(examples) == 1
    assert skipped == {"duplicate": 1, "conflict": 2, "generic_spam": 1, "overlap": 1}
    assert template_split("Order 123 https://one.invalid") == template_split(
        "ORDER 432 https://two.invalid"
    )


@pytest.mark.parametrize("row", [("ad", "example"), ("ham", " ")])
def test_unmapped_rows_fail(row: tuple[str, str]) -> None:
    with pytest.raises(ValueError):
        convert_sms([row], set())
