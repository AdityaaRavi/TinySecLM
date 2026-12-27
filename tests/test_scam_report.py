"""Check undefined rates, validity and false alarms on tiny offline cohorts."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
pytest.importorskip("transformers")
from scam_report import summarize


def test_one_sided_and_missing_decisions() -> None:
    rows = [dict(y=1, q=1), dict(y=1, q=0), dict(y=1, q=None)]
    scores = summarize(rows, "q")
    assert scores["valid"] == 2 and scores["n"] == 3
    assert scores["recall"] == 0.5 and scores["fnr"] == 0.5
    assert scores["precision"] is None and scores["fpr"] is None and scores["f1"] is None
    mixed = summarize([*rows, dict(y=0, q=1), dict(y=0, q=0)], "q")
    assert mixed["fpr"] == mixed["precision"] == mixed["f1"] == 0.5
