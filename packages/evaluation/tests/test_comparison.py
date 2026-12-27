"""Known-outcome checks for paired statistical comparisons and malformed outputs."""

import pytest

from tinyseclm_eval.comparison import (
    paired_validation_comparisons,
    summarize_validation_predictions,
    wilson_interval,
)


def test_all_row_accuracy_counts_invalid_as_wrong() -> None:
    records = [
        {
            "example_id": "a",
            "label": "benign",
            "prediction": "benign",
            "parse_valid": True,
            "parsing_warnings": ["removed Markdown code fence"],
        },
        {"example_id": "b", "label": "phishing", "prediction": None, "parse_valid": False},
    ]
    result = summarize_validation_predictions(records)
    assert result["accuracy"] == 1.0
    assert result["accuracy_all_rows"] == 0.5
    assert result["malformed_records"] == 1
    assert result["parser_recovered_records"] == 1
    assert result["unrecovered_structured_output_rate"] == 0.0
    assert result["parser_warning_counts"] == {"removed Markdown code fence": 1}
    assert result["accuracy_all_rows_ci95"][0] < 0.5 < result["accuracy_all_rows_ci95"][1]
    interval = wilson_interval(960, 1000)
    assert interval is not None
    assert interval == pytest.approx([0.94599, 0.97049], abs=0.00002)


def test_paired_bootstrap_direction_and_perfect_improvement() -> None:
    left = [
        {
            "example_id": str(i),
            "label": label,
            "prediction": "phishing" if label == "benign" else "benign",
            "parse_valid": True,
        }
        for i, label in enumerate(["benign", "benign", "phishing", "phishing"])
    ]
    right = [{**row, "prediction": row["label"]} for row in left]
    result = paired_validation_comparisons({"a": left, "b": right}, resamples=200)
    assert result[0]["accuracy_difference"] == 1.0
    assert result[0]["accuracy_difference_ci95"] == [1.0, 1.0]
    assert result[0]["f1_difference_ci95"] == [1.0, 1.0]
    assert result[0]["right_only_correct"] == 4
    assert result[0]["mcnemar_exact_p"] == 0.125
    assert result[0]["mcnemar_holm_p"] == 0.125
    assert result == paired_validation_comparisons({"a": left, "b": right}, resamples=200)


def test_paired_comparison_refuses_unpaired_or_duplicate_rows() -> None:
    row = {"example_id": "a", "label": "benign", "prediction": "benign", "parse_valid": True}
    with pytest.raises(ValueError, match="duplicate"):
        paired_validation_comparisons({"a": [row, row], "b": [row]}, resamples=100)
    with pytest.raises(ValueError, match="identical"):
        paired_validation_comparisons(
            {"a": [row], "b": [{**row, "example_id": "b"}]}, resamples=100
        )
