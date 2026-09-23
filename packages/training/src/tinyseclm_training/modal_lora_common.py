"""Pure, offline preparation and scoring for the Modal LoRA pilot."""

from __future__ import annotations

import hashlib
import heapq
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SOURCE_MANIFEST_ARTIFACTS = {
    "train": "mlx_train_jsonl",
    "valid": "mlx_validation_jsonl",
}
GPU_SECONDS_LIMIT = 5_400
GPU_NAME = "L4"
LISTED_COMPUTE_PER_SECOND = 0.000222 + 2 * 0.0000131 + 12 * 0.00000222
MAX_STEPS = 240
MAX_SEQUENCE_LENGTH = 1024
TRAIN_ROWS_PER_LABEL = 1_200
VALID_ROWS_PER_LABEL = 100


@dataclass(frozen=True)
class TinySecModalLoraVariation:
    """One controlled adapter depth and attention projection setting."""

    name: str
    modules: tuple[str, ...]
    first_layer: int
    rank: int = 8
    alpha: int = 16


VARIATIONS = (
    TinySecModalLoraVariation("qv_last8", ("q_proj", "v_proj"), 20),
    TinySecModalLoraVariation("qv_last16", ("q_proj", "v_proj"), 12),
    TinySecModalLoraVariation("qv_all28", ("q_proj", "v_proj"), 0),
    TinySecModalLoraVariation("attention_last16", ("q_proj", "k_proj", "v_proj", "o_proj"), 12),
    TinySecModalLoraVariation("attention_all28", ("q_proj", "k_proj", "v_proj", "o_proj"), 0),
)


def sha256_file(path: Path) -> str:
    """Fingerprint a local input or staged artifact without loading it all into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checked_record(line: str, source: Path, line_number: int) -> tuple[str, str]:
    try:
        record = json.loads(line)
        messages = record["messages"]
        if len(messages) != 3 or [item["role"] for item in messages] != [
            "system",
            "user",
            "assistant",
        ]:
            raise ValueError("expected system/user/assistant messages")
        if not all(isinstance(item["content"], str) and item["content"] for item in messages):
            raise ValueError("empty or non-string message")
        target = json.loads(messages[-1]["content"])
        label = target["label"]
        if label not in ("benign", "phishing") or not 0 <= target["risk_score"] <= 1:
            raise ValueError("invalid target")
        return label, hashlib.sha256(messages[1]["content"].encode()).hexdigest()
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid SFT record at {source}:{line_number}: {exc}") from exc


def _select_rows(source: Path, destination: Path, per_label: int, seed: int) -> dict[str, Any]:
    # A bounded heap chooses the same rows even if source order changes.
    buckets: dict[str, list[tuple[int, str, str]]] = {"benign": [], "phishing": []}
    source_rows = 0
    with source.open(encoding="utf-8") as handle:
        for source_rows, line in enumerate(handle, 1):
            label, content_hash = _checked_record(line, source, source_rows)
            rank = int(hashlib.sha256(f"{seed}:{content_hash}".encode()).hexdigest(), 16)
            heap = buckets[label]
            entry = (-rank, content_hash, line)
            if len(heap) < per_label:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)
    if any(len(rows) < per_label for rows in buckets.values()):
        raise ValueError(f"{source} has too few examples for a balanced sample")
    selected = sorted((entry for rows in buckets.values() for entry in rows), reverse=True)
    hashes = [entry[1] for entry in selected]
    if len(set(hashes)) != len(hashes):
        raise ValueError(f"duplicate selected user content in {source}")
    with destination.open("w", encoding="utf-8") as handle:
        for _, _, line in selected:
            handle.write(line)
    return {
        "source_rows": source_rows,
        "selected_rows": len(selected),
        "selected_labels": {label: len(rows) for label, rows in buckets.items()},
        "selected_content_hashes": hashes,
        "source_sha256": sha256_file(source),
        "staged_sha256": sha256_file(destination),
    }


def prepare_modal_lora_data(data_dir: Path, output_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Verify the frozen MeAJOR split and stage train/validation samples only."""
    manifest_path = data_dir.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"source split manifest missing: {manifest_path}")
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source_manifest["source"]["dataset"] != "MeAJOR":
        raise ValueError("expected the frozen MeAJOR source")
    if source_manifest["selection_policy"]["trainable_splits"] != ["train"]:
        raise ValueError("source manifest does not protect the test split")
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}
    for name, count in (
        ("train", TRAIN_ROWS_PER_LABEL),
        ("valid", VALID_ROWS_PER_LABEL),
    ):
        summaries[name] = _select_rows(
            data_dir / f"{name}.jsonl", output_dir / f"{name}.jsonl", count, seed
        )
        expected = source_manifest["artifacts"][SOURCE_MANIFEST_ARTIFACTS[name]]["sha256"]
        if summaries[name]["source_sha256"] != expected:
            raise ValueError(f"{name} source checksum differs from frozen manifest")
    if set(summaries["train"]["selected_content_hashes"]) & set(
        summaries["valid"]["selected_content_hashes"]
    ):
        raise ValueError("train and validation samples overlap")
    for summary in summaries.values():
        del summary["selected_content_hashes"]
    data_id = hashlib.sha256(
        (summaries["train"]["staged_sha256"] + summaries["valid"]["staged_sha256"]).encode()
    ).hexdigest()[:20]
    result = {
        "data_id": data_id,
        "seed": seed,
        "source_artifact_version": source_manifest["artifact_version"],
        "source_dataset": source_manifest["source"]["dataset"],
        "source_version": source_manifest["source"]["version"],
        "source_license": source_manifest["source"]["license"],
        "source_manifest_sha256": sha256_file(manifest_path),
        "prompt_sha256": source_manifest["prompt"]["sha256"],
        "split": {"train": summaries["train"], "validation": summaries["valid"]},
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "variations": [asdict(item) for item in VARIATIONS],
        "max_steps": MAX_STEPS,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "protected_test_used": False,
    }
    (output_dir / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def estimate_modal_lora_ceiling(variations: int = 5) -> float:
    """Conservative listed-price ceiling for configured GPU, CPU, and RAM time."""
    return round(variations * GPU_SECONDS_LIMIT * LISTED_COMPUTE_PER_SECOND, 2)


def summarize_modal_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Count validity and binary outcomes, keeping invalid output visible."""
    tn = fp = fn = tp = invalid = 0
    for record in records:
        label = record["label"]
        predicted = record.get("prediction")
        if predicted not in ("benign", "phishing"):
            invalid += 1
        elif label == "benign" and predicted == "benign":
            tn += 1
        elif label == "benign":
            fp += 1
        elif predicted == "phishing":
            tp += 1
        else:
            fn += 1
    parsed = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    total = len(records)
    latencies = [item["latency_ms"] for item in records if "latency_ms" in item]
    probability_rows = [
        item
        for item in records
        if item.get("prediction") in ("benign", "phishing")
        and isinstance(item.get("risk_score"), (int, float))
    ]
    brier = (
        sum(
            (item["risk_score"] - int(item["label"] == "phishing")) ** 2
            for item in probability_rows
        )
        / len(probability_rows)
        if probability_rows
        else None
    )
    return {
        "total_records": total,
        "parsed_records": parsed,
        "malformed_records": invalid,
        "valid_structured_output_rate": parsed / total if total else 0.0,
        "accuracy": (tn + tp) / parsed if parsed else 0.0,
        "accuracy_all_rows": (tn + tp) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_count": fp,
        "false_negative_count": fn,
        "false_positive_rate": fp / (tn + fp) if tn + fp else 0.0,
        "false_negative_rate": fn / (tp + fn) if tp + fn else 0.0,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "average_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "brier_score": brier,
    }
