"""Offline checks for the fixed synthetic validation cohort."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import context_trial as trial


def test_context_pairs(tmp_path: Path) -> None:
    records = trial.challenge()
    assert len(records) == 72
    assert all(e.provenance.synthetic and e.split == "validation" for e in records)
    assert len({e.example_id for e in records}) == 72
    reordered = tmp_path / "reverse.jsonl"
    reordered.write_text("\n".join(reversed(trial.DATA.read_text().splitlines())))
    assert trial.challenge(reordered) == list(reversed(records))
    for i in range(60, 72, 2):
        a, b = records[i : i + 2]
        assert a.messages[-1] == b.messages[-1]
        assert a.messages[0] != b.messages[0]
        assert a.label != b.label


@pytest.mark.parametrize("issue", ["unknown", "copy", "missing", "leak"])
def test_invalid_challenge(tmp_path: Path, issue: str, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = list(map(json.loads, trial.DATA.read_text().splitlines()))
    if issue == "unknown":
        rows[0]["label"] = "unknown"
    elif issue == "copy":
        rows[0]["turns"] = rows[1]["turns"]
    elif issue == "missing":
        rows.pop()
    else:
        fake = tmp_path / "train.jsonl"
        text = rows[0]["turns"][0]
        fake.write_text(
            json.dumps({"messages": [{}, {"content": "Conversation:\n[0] sender: " + text}]})
        )
        monkeypatch.setattr(trial.quick, "train", fake)
        monkeypatch.setattr(
            trial.quick,
            "digest",
            lambda _: "1bdf6ef74613241f94fb88bc3621b273cee788e0456f493f04ea8a70dfb8a314",
        )
        with pytest.raises(ValueError, match="overlap"):
            trial.freeze([text.upper()])
        return
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        trial.challenge(path)
