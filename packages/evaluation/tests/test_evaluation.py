"""Test prompt reproducibility and known aggregate classification outcomes.

Small deterministic records verify safe prompt rendering, hashes, confusion
counts, structured-output validity, and the contents of manual error-analysis
artifacts without invoking a network model.
"""

from pathlib import Path

from tinyseclm_core.schemas import Message
from tinyseclm_eval.aggregate import aggregate_predictions, error_records
from tinyseclm_eval.prompt import load_prompt


def test_prompt_hash_and_safe_render() -> None:
    prompt = load_prompt(Path("configs/prompts/phishing_binary_v1.txt"))
    rendered = prompt.render([Message(role="sender", text="literal {conversation}")])
    assert len(prompt.sha256) == 64
    assert "literal {conversation}" in rendered


def test_aggregate_known_predictions() -> None:
    records = [
        {"example_id": "1", "label": "benign", "prediction": "phishing", "parse_valid": True},
        {"example_id": "2", "label": "phishing", "prediction": "phishing", "parse_valid": True},
        {"example_id": "3", "label": "phishing", "prediction": None, "parse_valid": False},
    ]
    summary = aggregate_predictions(records)
    assert summary["accuracy"] == 0.5
    assert summary["false_positive_count"] == 1
    assert summary["malformed_records"] == 1
    assert {row["error_type"] for row in error_records(records)} == {
        "false_positive",
        "malformed",
    }
