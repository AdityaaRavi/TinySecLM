"""Freeze a balanced inference benchmark from verified train/validation SFT artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tinyseclm_training.modal_lora_common import (
    MAX_SEQUENCE_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    VARIATIONS,
    _checked_record,
    sha256_file,
)


def normalized_validation_input_hash(text: str) -> str:
    """Identify duplicate inputs despite case or whitespace differences."""
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().casefold()).encode()).hexdigest()


def freeze_modal_checkpoints(pilot_dir: Path) -> list[dict[str, Any]]:
    """Fingerprint the base identity and every saved, compatible PEFT adapter."""
    models: list[dict[str, Any]] = [
        {
            "run_id": "base",
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "adapted_layers": 0,
            "projection_group": "base",
            "adapter_weights_bytes": 0,
            "trainable_parameters": 0,
        }
    ]
    for variation in VARIATIONS:
        directory = pilot_dir / variation.name
        metadata_path = directory / "run-metadata.json"
        metadata = json.loads(metadata_path.read_text())
        if (metadata["model"], metadata["model_revision"]) != (MODEL_ID, MODEL_REVISION):
            raise ValueError(f"incompatible checkpoint: {variation.name}")
        adapter_dir = directory / "adapter"
        weights = adapter_dir / "adapter_model.safetensors"
        with weights.open("rb") as handle:
            header = json.loads(handle.read(int.from_bytes(handle.read(8), "little")))
        parameters = sum(
            math.prod(tensor["shape"]) for name, tensor in header.items() if name != "__metadata__"
        )
        models.append(
            {
                "run_id": variation.name,
                "model": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "adapted_layers": 28 - variation.first_layer,
                "projection_group": "qv" if len(variation.modules) == 2 else "attention",
                "adapter_relative_path": f"{pilot_dir.name}/{variation.name}/adapter",
                "adapter_files_sha256": {
                    str(path.relative_to(adapter_dir)): sha256_file(path)
                    for path in sorted(adapter_dir.rglob("*"))
                    if path.is_file()
                },
                "adapter_weights_bytes": weights.stat().st_size,
                "trainable_parameters": parameters,
                "training_metadata_sha256": sha256_file(metadata_path),
                "training_metadata": metadata,
            }
        )
    return models


def prepare_validation_benchmark(
    source_dir: Path,
    pilot_dir: Path,
    output_dir: Path,
    token_count: Callable[[list[dict[str, str]]], int],
    *,
    models: list[dict[str, Any]],
    samples_per_label: int = 2500,
    seed: str = "tinyseclm-validation5000-v1",
) -> dict[str, Any]:
    """Select after eligibility checks; exclude pilot predictions and all training content.

    Only train.jsonl and valid.jsonl are opened. The frozen input file contains
    no assistant targets; labels live separately and are joined only for scoring.
    Existing outputs are refused to protect benchmark and checkpoint identity.
    """
    if samples_per_label <= 0 or not seed.strip():
        raise ValueError("positive sample size and a non-empty seed are required")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite frozen benchmark: {output_dir}")
    manifest_path = source_dir.parent / "manifest.json"
    source_manifest = json.loads(manifest_path.read_text())
    if source_manifest["selection_policy"]["trainable_splits"] != ["train"]:
        raise ValueError("source manifest does not protect test data")
    if source_manifest["source"]["dataset"] != "MeAJOR":
        raise ValueError("expected frozen MeAJOR data")
    for model in models:
        metadata = model.get("training_metadata")
        if metadata and metadata["prompt_sha256"] != source_manifest["prompt"]["sha256"]:
            raise ValueError("checkpoint prompt differs from source prompt")
    for name, key in (("train", "mlx_train_jsonl"), ("valid", "mlx_validation_jsonl")):
        if sha256_file(source_dir / f"{name}.jsonl") != source_manifest["artifacts"][key]["sha256"]:
            raise ValueError(f"{name} checksum differs from frozen source manifest")

    train_hashes: set[str] = set()
    with (source_dir / "train.jsonl").open() as handle:
        for number, line in enumerate(handle, 1):
            _checked_record(line, source_dir / "train.jsonl", number)
            train_hashes.add(
                normalized_validation_input_hash(json.loads(line)["messages"][1]["content"])
            )

    pilot_ids: set[str] = set()
    pilot_files: dict[str, str] = {}
    for path in sorted(pilot_dir.glob("*/predictions.jsonl")):
        pilot_files[str(path.relative_to(pilot_dir))] = sha256_file(path)
        with path.open() as handle:
            for line in handle:
                pilot_ids.add(json.loads(line)["example_id"])
    if not pilot_files:
        raise ValueError("no pilot prediction IDs available for exclusion")

    buckets: dict[str, list[dict[str, Any]]] = {"benign": [], "phishing": []}
    exclusions: Counter[str] = Counter()
    eligible_counts: Counter[str] = Counter()
    seen: set[str] = set()
    source_rows = 0
    with (source_dir / "valid.jsonl").open() as handle:
        for source_rows, line in enumerate(handle, 1):
            label, example_id = _checked_record(line, source_dir / "valid.jsonl", source_rows)
            messages = json.loads(line)["messages"]
            content_hash = normalized_validation_input_hash(messages[1]["content"])
            if content_hash in train_hashes:
                raise ValueError("normalized validation content overlaps training data")
            if content_hash in seen:
                raise ValueError("duplicate normalized validation input")
            seen.add(content_hash)
            full_length = token_count(messages)
            if full_length > MAX_SEQUENCE_LENGTH:
                exclusions["exceeds_1024_tokens"] += 1
                continue
            eligible_counts[label] += 1
            if example_id in pilot_ids:
                exclusions["previously_scored_pilot"] += 1
                continue
            buckets[label].append(
                {
                    "example_id": example_id,
                    "label": label,
                    "messages": messages[:2],
                    "normalized_content_sha256": content_hash,
                    "eligibility_token_count": full_length,
                    "selection_rank": hashlib.sha256(f"{seed}\0{example_id}".encode()).hexdigest(),
                }
            )
    if any(len(rows) < samples_per_label for rows in buckets.values()):
        raise ValueError("not enough eligible, previously unscored examples in each class")
    selected = sorted(
        [
            row
            for rows in buckets.values()
            for row in sorted(rows, key=lambda item: item["selection_rank"])[:samples_per_label]
        ],
        key=lambda item: item["selection_rank"],
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "frozen"
        staged.mkdir()
        with (
            (staged / "inputs.jsonl").open("w") as inputs,
            (staged / "labels.jsonl").open("w") as labels,
        ):
            for row in selected:
                inputs.write(
                    json.dumps(
                        {
                            key: row[key]
                            for key in ("example_id", "messages", "eligibility_token_count")
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                labels.write(
                    json.dumps(
                        {
                            key: row[key]
                            for key in ("example_id", "label", "normalized_content_sha256")
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        files = {name: sha256_file(staged / name) for name in ("inputs.jsonl", "labels.jsonl")}
        manifest = {
            "schema_version": "1.0",
            "benchmark_id": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[
                :20
            ],
            "purpose": "frozen_checkpoint_model_selection_validation",
            "seed": seed,
            "split": "validation",
            "total_records": len(selected),
            "labels": {"benign": samples_per_label, "phishing": samples_per_label},
            "source_rows": source_rows,
            "eligible_before_pilot_exclusion": dict(eligible_counts),
            "exclusions": dict(exclusions),
            "eligible_after_pilot_exclusion": {key: len(rows) for key, rows in buckets.items()},
            "eligible_not_selected": sum(map(len, buckets.values())) - len(selected),
            "train_validation_normalized_overlap": 0,
            "protected_test_used": False,
            "source_manifest_sha256": sha256_file(manifest_path),
            "source": source_manifest["source"],
            "prompt_sha256": source_manifest["prompt"]["sha256"],
            "pilot_prediction_files_sha256": pilot_files,
            "files_sha256": files,
            "models": models,
            "eligibility_policy": "complete original SFT chat including target <= 1024 tokens",
            "selection_policy": "lowest SHA256(seed + NUL + input ID) per class after exclusions",
            "limitations": [
                "intra-source exact-content-disjoint evaluation; near duplicates not ruled out",
                "balanced prevalence; precision and F1 need not match deployment prevalence",
                "excludes Modal pilot predictions; older MLX validation exposure is not ruled out",
                "single training seed; sampling intervals do not measure training variability",
                "base-model pretraining overlap is unknown",
            ],
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staged.rename(output_dir)
    return manifest
