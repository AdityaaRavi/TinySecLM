"""Test prompt reproducibility and known aggregate classification outcomes.

Small deterministic records verify safe prompt rendering, hashes, confusion
counts, structured-output validity, and the contents of manual error-analysis
artifacts without invoking a network model.
"""

import json
from pathlib import Path

from tinyseclm_core.schemas import Message
from tinyseclm_datasets.adapters.fixture_dataset import FixtureDatasetAdapter
from tinyseclm_eval.aggregate import aggregate_predictions, error_records
from tinyseclm_eval.api_runner import select_evaluation_examples
from tinyseclm_eval.experiments import list_completed_evaluation_experiments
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


def test_experiment_inventory_reads_only_completed_results(tmp_path: Path) -> None:
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    (run_directory / "run-metadata.json").write_text(
        json.dumps({"run_id": "run", "model": "Qwen", "backend": "local-mlx"})
    )
    (run_directory / "summary.json").write_text(
        json.dumps(
            {
                "precision": 0.7,
                "recall": 0.8,
                "f1": 0.75,
                "false_positive_rate": 0.2,
                "valid_structured_output_rate": 1.0,
                "total_records": 8,
            }
        )
    )
    experiments = list_completed_evaluation_experiments(tmp_path)
    assert len(experiments) == 1
    assert experiments[0].metrics.f1 == 0.75


def test_quick_evaluation_selection_is_balanced_and_deterministic() -> None:
    examples = FixtureDatasetAdapter().convert().records
    first = select_evaluation_examples(examples, examples_per_label=2, sample_seed="quick-v1")
    second = select_evaluation_examples(examples, examples_per_label=2, sample_seed="quick-v1")
    assert [example.example_id for example in first] == [example.example_id for example in second]
    assert [example.label.value for example in first].count("benign") == 2
    assert [example.label.value for example in first].count("phishing") == 2
