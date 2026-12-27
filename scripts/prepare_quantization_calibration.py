"""Freeze a small, balanced, training-only calibration corpus for importance quantization."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

from tinyseclm_eval.quantization import artifact_sha256, write_quantization_json
from tinyseclm_training.modal_lora_common import MODEL_REVISION, _checked_record
from tinyseclm_training.validation_benchmark import normalized_validation_input_hash

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Select 128 examples per class by hash; never read the protected test split."""
    from transformers import AutoTokenizer

    output = ROOT / "artifacts/processed/meajor-quantization-calibration-v1"
    if output.exists():
        manifest = json.loads((output / "manifest.json").read_text())
        if artifact_sha256(output / "inputs.jsonl") != manifest["inputs_sha256"]:
            raise ValueError("existing calibration corpus checksum mismatch")
        print("Reusing immutable training-only calibration corpus")
        return
    source = ROOT / "artifacts/processed/meajor-v2-content-hash-lora-v2"
    source_manifest = json.loads((source / "manifest.json").read_text())
    path = source / "mlx-lora-data/train.jsonl"
    if source_manifest["selection_policy"]["trainable_splits"] != ["train"]:
        raise ValueError("source manifest does not protect test data")
    if artifact_sha256(path) != source_manifest["artifacts"]["mlx_train_jsonl"]["sha256"]:
        raise ValueError("training source differs from frozen manifest")
    benchmark = ROOT / "artifacts/processed/meajor-validation5000-v1"
    validation_hashes = {
        json.loads(line)["normalized_content_sha256"]
        for line in (benchmark / "labels.jsonl").read_text().splitlines()
    }
    tokenizer: Any = AutoTokenizer.from_pretrained(
        ROOT / "artifacts/models/Qwen2.5-1.5B-Instruct" / MODEL_REVISION,
        local_files_only=True,
    )
    buckets: dict[str, list[tuple[str, str, list[dict[str, str]]]]] = {"benign": [], "phishing": []}
    for number, line in enumerate(path.open(), 1):
        label, example_id = _checked_record(line, path, number)
        rank = hashlib.sha256(f"tinyseclm-calibration-v1\0{example_id}".encode()).hexdigest()
        buckets[label].append((rank, example_id, json.loads(line)["messages"]))
    selected = []
    counts: dict[str, int] = {}
    seen: set[str] = set()
    exclusions = {"too_long_before_target_count": 0, "duplicate_normalized_content": 0}
    for label, candidates in buckets.items():
        count = 0
        for rank, example_id, messages in sorted(candidates):
            normalized = normalized_validation_input_hash(messages[1]["content"])
            if normalized in validation_hashes:
                raise ValueError("calibration training content overlaps frozen validation")
            if normalized in seen:
                exclusions["duplicate_normalized_content"] += 1
                continue
            if (
                len(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False))
                > 1024
            ):
                exclusions["too_long_before_target_count"] += 1
                continue
            seen.add(normalized)
            selected.append((rank, {"example_id": example_id, "messages": messages[:2]}))
            count += 1
            if count == 128:
                break
        counts[label] = count
    if counts != {"benign": 128, "phishing": 128}:
        raise ValueError("not enough eligible training calibration examples")
    output.mkdir(parents=True)
    (output / "inputs.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for _, row in sorted(selected))
    )
    write_quantization_json(
        output / "manifest.json",
        {
            "split": "train",
            "protected_test_used": False,
            "validation_used_for_calibration": False,
            "total_records": 256,
            "labels": counts,
            "source_rows": sum(map(len, buckets.values())),
            "source_train_sha256": artifact_sha256(path),
            "source_manifest_sha256": artifact_sha256(source / "manifest.json"),
            "prompt_sha256": source_manifest["prompt"]["sha256"],
            "inputs_sha256": artifact_sha256(output / "inputs.jsonl"),
            "seed": "tinyseclm-calibration-v1",
            "exclusions_in_ranked_candidates": exclusions,
            "tokenizer_revision": MODEL_REVISION,
            "packages": {n: importlib.metadata.version(n) for n in ("transformers", "tokenizers")},
        },
    )
    print(
        json.dumps(
            {
                "records": len(selected),
                "labels": counts,
                "test_used": False,
                "validation_overlap": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
