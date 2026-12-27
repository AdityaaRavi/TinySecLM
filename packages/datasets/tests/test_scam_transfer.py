"""Offline fixtures for source-specific labels, windows, leakage and provenance."""

from pathlib import Path

import pytest

from tinyseclm_datasets.adapters.historical_mail import historical_key
from tinyseclm_datasets.adapters.scam_transfer import convert_transfer, read_transfer, window


@pytest.mark.parametrize(
    ("source", "native", "label"),
    [
        ("finance", "ham", "benign"),
        ("finance", "scam", "phishing"),
        ("smishx", "legitimate", "benign"),
        ("smishx", "smishing", "phishing"),
        ("lovefraud", "scam conversation", "phishing"),
        ("ncsu", "phishing", "phishing"),
        ("puget", "phishing", "phishing"),
    ],
)
def test_transfer_mapping(source: str, native: str, label: str) -> None:
    rows = [("1", native, "Example"), ("2", native, "example "), ("3", native, "Held")]
    records, skips = convert_transfer(source, rows, {historical_key("held")})
    assert skips == {"duplicate": 1, "overlap": 1}
    (row,) = records
    assert row.label == label and row.native_label == native and row.split == "validation"
    assert row.provenance.source_dataset == source and row.provenance.source_url
    assert (
        convert_transfer(source, rows[::-1], {historical_key("held")})[0][0].example_id
        == row.example_id
    )
    with pytest.raises(ValueError, match="unknown"):
        convert_transfer(source, [("1", "bad", "Example")], set())


def test_transfer_conflicts_and_integrity(tmp_path: Path) -> None:
    _, skips = convert_transfer(
        "smishx",
        [
            ("1", "smishing", "X"),
            ("2", "legitimate", "x"),
            ("3", "spam", "Y"),
            ("4", "legitimate", " "),
        ],
        set(),
    )
    assert skips == {"conflict": 2, "generic_spam": 1, "empty": 1}
    (tmp_path / "ncsu.csv").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="drift"):
        read_transfer(tmp_path, "ncsu")


def test_excerpt() -> None:
    assert (
        window("PFB\nHi there!\nOther\nSend money please.\nOther\nThanks!")
        == "A:\nHi there!\nB:\nSend money please.\nB:\nThanks!"
    )
    assert window("No transaction") == ""
    assert len(window("x" * 600 + " gift card " + "x" * 600)) == 650
