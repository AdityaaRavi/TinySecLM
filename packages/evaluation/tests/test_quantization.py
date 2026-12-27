"""Offline safeguards for compression quality budgets and resumable predictions."""

import json
from pathlib import Path

import pytest

from tinyseclm_eval.quantization import (
    artifact_sha256,
    compression_quality_checks,
    finalize_quantization_predictions,
    parsed_quantization_prediction,
    persist_quantization_batch,
    resume_quantization_predictions,
    verified_validation_inputs,
)


def _benchmark(directory: Path) -> None:
    directory.mkdir()
    (directory / "inputs.jsonl").write_text(
        json.dumps(
            {
                "example_id": "a",
                "messages": [
                    {"role": "system", "content": "classify"},
                    {"role": "user", "content": "synthetic fixture"},
                ],
            }
        )
        + "\n"
    )
    (directory / "labels.jsonl").write_text(
        json.dumps({"example_id": "a", "label": "benign"}) + "\n"
    )
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "split": "validation",
                "protected_test_used": False,
                "total_records": 1,
                "files_sha256": {
                    n: artifact_sha256(directory / n) for n in ("inputs.jsonl", "labels.jsonl")
                },
            }
        )
    )


def test_prediction_resume_and_labels_join_after_inference(tmp_path: Path) -> None:
    benchmark, output = tmp_path / "benchmark", tmp_path / "output"
    _benchmark(benchmark)
    _, inputs = verified_validation_inputs(benchmark)
    assert "label" not in inputs[0]
    assert resume_quantization_predictions(output, {"a"}, {"dtype": "BF16"}) == {}
    prediction = parsed_quantization_prediction("a", '{"label":"benign","risk_score":0}')
    assert "label" not in prediction
    persist_quantization_batch(output, [prediction])
    resumed = resume_quantization_predictions(output, {"a"}, {"dtype": "BF16"})
    assert resumed == {"a": prediction}
    digest = finalize_quantization_predictions(benchmark, output, resumed)
    assert digest == artifact_sha256(output / "predictions.jsonl")
    assert json.loads((output / "predictions.jsonl").read_text())["label"] == "benign"
    with pytest.raises(ValueError, match="specification"):
        resume_quantization_predictions(output, {"a"}, {"dtype": "Q4"})
    with pytest.raises(ValueError, match="incomplete"):
        finalize_quantization_predictions(benchmark, output, {})


def test_corruption_and_protected_split_fail_closed(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark"
    _benchmark(benchmark)
    with (benchmark / "inputs.jsonl").open("a") as handle:
        handle.write("changed\n")
    with pytest.raises(ValueError, match="checksum"):
        verified_validation_inputs(benchmark)
    manifest = json.loads((benchmark / "manifest.json").read_text())
    manifest["split"] = "test"
    (benchmark / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="validation"):
        verified_validation_inputs(benchmark)


def test_quality_budget_inclusive_and_invalid_output_veto() -> None:
    reference = {
        "total_records": 5000,
        "accuracy_all_rows": 0.96,
        "f1": 0.96,
        "recall": 0.96,
        "false_positive_rate": 0.04,
        "valid_structured_output_rate": 1.0,
    }
    candidate = {
        **reference,
        "accuracy_all_rows": 0.94,
        "f1": 0.94,
        "recall": 0.94,
        "false_positive_rate": 0.06,
    }
    assert compression_quality_checks(reference, candidate, maximum_loss=0.02)["passed"]
    assert not compression_quality_checks(
        reference, {**candidate, "valid_structured_output_rate": 0.9998}, maximum_loss=0.02
    )["passed"]
    assert not compression_quality_checks(reference, candidate, maximum_loss=0.005)["passed"]
    invalid = parsed_quantization_prediction("a", "not JSON")
    assert invalid["parse_valid"] is False and invalid["prediction"] is None
