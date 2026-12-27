"""Offline leakage, sampling, immutability and inference-input checks."""

import hashlib
import json
from pathlib import Path

import pytest

from tinyseclm_training.modal_lora_common import sha256_file
from tinyseclm_training.validation_benchmark import prepare_validation_benchmark


def _sft(label: str, text: str) -> str:
    return (
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "instructions"},
                    {"role": "user", "content": text},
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


def _sources(root: Path) -> tuple[Path, Path]:
    source = root / "source" / "mlx-lora-data"
    source.mkdir(parents=True)
    (source / "train.jsonl").write_text(_sft("benign", "training only"))
    (source / "valid.jsonl").write_text(
        "".join(
            _sft(label, f"{label} email {index}")
            for label in ("benign", "phishing")
            for index in range(8)
        )
        + _sft("phishing", "long " * 300)
    )
    manifest = {
        "selection_policy": {"trainable_splits": ["train"]},
        "source": {"dataset": "MeAJOR", "version": "fixture", "license": "CC-BY-4.0"},
        "prompt": {"sha256": "a" * 64},
        "artifacts": {
            key: {"sha256": sha256_file(source / name)}
            for key, name in (
                ("mlx_train_jsonl", "train.jsonl"),
                ("mlx_validation_jsonl", "valid.jsonl"),
            )
        },
    }
    (source.parent / "manifest.json").write_text(json.dumps(manifest))
    pilot = root / "pilot" / "base_validation"
    pilot.mkdir(parents=True)
    prior = hashlib.sha256(b"phishing email 0").hexdigest()
    (pilot / "predictions.jsonl").write_text(json.dumps({"example_id": prior}) + "\n")
    return source, pilot.parent


def test_frozen_selection_is_balanced_deterministic_and_label_free(tmp_path: Path) -> None:
    source, pilot = _sources(tmp_path)
    one, two = tmp_path / "one", tmp_path / "two"
    manifests = [
        prepare_validation_benchmark(
            source,
            pilot,
            output,
            lambda messages: len(messages[1]["content"]),
            models=[],
            samples_per_label=2,
        )
        for output in (one, two)
    ]
    assert manifests[0] == manifests[1]
    assert manifests[0]["labels"] == {"benign": 2, "phishing": 2}
    assert manifests[0]["exclusions"] == {"exceeds_1024_tokens": 1, "previously_scored_pilot": 1}
    assert (one / "inputs.jsonl").read_bytes() == (two / "inputs.jsonl").read_bytes()
    inputs = [json.loads(line) for line in (one / "inputs.jsonl").read_text().splitlines()]
    for row in inputs:
        assert "label" not in row
        assert [message["role"] for message in row["messages"]] == ["system", "user"]
        assert row["example_id"] != hashlib.sha256(b"phishing email 0").hexdigest()
    assert not (one / "test.jsonl").exists()
    with pytest.raises(FileExistsError):
        prepare_validation_benchmark(
            source, pilot, one, lambda _: 1, models=[], samples_per_label=2
        )


def test_checksum_mismatch_and_insufficient_sample_fail_closed(tmp_path: Path) -> None:
    source, pilot = _sources(tmp_path)
    with pytest.raises(ValueError, match="not enough"):
        prepare_validation_benchmark(
            source, pilot, tmp_path / "too-large", lambda _: 1, models=[], samples_per_label=20
        )
    with (source / "valid.jsonl").open("a") as handle:
        handle.write(_sft("benign", "changed"))
    with pytest.raises(ValueError, match="checksum"):
        prepare_validation_benchmark(
            source, pilot, tmp_path / "changed", lambda _: 1, models=[], samples_per_label=2
        )
    assert not (tmp_path / "changed").exists()


def test_normalized_train_validation_overlap_fails(tmp_path: Path) -> None:
    source, pilot = _sources(tmp_path)
    (source / "train.jsonl").write_text(_sft("benign", "  BENIGN   EMAIL 0 "))
    path = source.parent / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["artifacts"]["mlx_train_jsonl"]["sha256"] = sha256_file(source / "train.jsonl")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlaps training"):
        prepare_validation_benchmark(
            source, pilot, tmp_path / "overlap", lambda _: 1, models=[], samples_per_label=2
        )
