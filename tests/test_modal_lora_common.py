"""Offline checks for the bounded Modal data and metric helpers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tinyseclm_training.modal_lora_common import (
    estimate_modal_lora_ceiling,
    prepare_modal_lora_data,
    sha256_file,
    summarize_modal_predictions,
)


def _record(label: str, number: int) -> str:
    return (
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": f"email {label} {number}"},
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {"label": label, "risk_score": float(label == "phishing")}
                        ),
                    },
                ]
            }
        )
        + "\n"
    )


def test_staging_is_deterministic_and_excludes_test() -> None:
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        data = root / "mlx-lora-data"
        data.mkdir()
        for name in ("train", "valid", "test"):
            (data / f"{name}.jsonl").write_text(
                "".join(
                    _record(label, number)
                    for label in ("benign", "phishing")
                    for number in range(6)
                )
            )
        manifest = {
            "artifact_version": "fixture",
            "source": {"dataset": "MeAJOR", "version": "2.0", "license": "CC-BY-4.0"},
            "selection_policy": {"trainable_splits": ["train"]},
            "artifacts": {
                "mlx_train_jsonl": {"sha256": sha256_file(data / "train.jsonl")},
                "mlx_validation_jsonl": {"sha256": sha256_file(data / "valid.jsonl")},
            },
            "prompt": {"sha256": "a" * 64},
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        with (
            patch("tinyseclm_training.modal_lora_common.TRAIN_ROWS_PER_LABEL", 3),
            patch("tinyseclm_training.modal_lora_common.VALID_ROWS_PER_LABEL", 2),
        ):
            # Separate content between source splits is an invariant of the real manifest.
            (data / "valid.jsonl").write_text(
                "".join(
                    _record(label, number + 100)
                    for label in ("benign", "phishing")
                    for number in range(6)
                )
            )
            manifest["artifacts"]["mlx_validation_jsonl"]["sha256"] = sha256_file(
                data / "valid.jsonl"
            )
            (root / "manifest.json").write_text(json.dumps(manifest))
            first = prepare_modal_lora_data(data, root / "staged-one")
            second = prepare_modal_lora_data(data, root / "staged-two")
        assert first["data_id"] == second["data_id"]
        assert first["split"]["train"]["selected_rows"] == 6
        assert first["split"]["validation"]["selected_rows"] == 4
        assert not first["protected_test_used"]
        assert not (root / "staged-one" / "test.jsonl").exists()


def test_scoring_keeps_malformed_outputs_visible() -> None:
    summary = summarize_modal_predictions(
        [
            {"label": "benign", "prediction": "benign", "risk_score": 0.1},
            {"label": "phishing", "prediction": "phishing", "risk_score": 0.8},
            {"label": "benign", "prediction": None},
        ]
    )
    assert summary["parsed_records"] == 2
    assert summary["malformed_records"] == 1
    assert summary["accuracy_all_rows"] == 2 / 3
    assert summary["brier_score"] is not None
    assert estimate_modal_lora_ceiling() < 20
