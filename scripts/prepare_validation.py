"""Freeze the validation-5000 benchmark and the six Modal checkpoint identities."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path
from typing import Any

from tinyseclm_training.modal_lora_common import MODEL_REVISION, sha256_file
from tinyseclm_training.validation_benchmark import (
    freeze_modal_checkpoints,
    prepare_validation_benchmark,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Use only the pinned local tokenizer; download no weights or datasets."""
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "artifacts/processed/meajor-validation5000-v1"
    )
    args = parser.parse_args()
    tokenizer_dir = ROOT / "artifacts/models/Qwen2.5-1.5B-Instruct" / MODEL_REVISION
    tokenizer: Any = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    source_dir = ROOT / "artifacts/processed/meajor-v2-content-hash-lora-v2/mlx-lora-data"
    source_manifest = json.loads((source_dir.parent / "manifest.json").read_text())
    if (
        sha256_file(ROOT / "configs/prompts/phishing_binary_v1.txt")
        != source_manifest["prompt"]["sha256"]
    ):
        raise ValueError("current prompt differs from frozen training prompt")

    def count(messages: list[dict[str, str]]) -> int:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
        return len(encoded)

    manifest = prepare_validation_benchmark(
        source_dir,
        ROOT / "artifacts/modal-lora-results/0e5edda4cb6f2a01c1a8",
        args.output_dir.resolve(),
        count,
        models=freeze_modal_checkpoints(ROOT / "artifacts/modal-lora-results/0e5edda4cb6f2a01c1a8"),
    )
    preparation = {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "script_sha256": sha256_file(Path(__file__)),
        "sampling_module_sha256": sha256_file(
            ROOT / "packages/training/src/tinyseclm_training/validation_benchmark.py"
        ),
        "tokenizer_revision": MODEL_REVISION,
        "tokenizer_files_sha256": {
            name: sha256_file(tokenizer_dir / name)
            for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
        },
        "packages": {
            name: importlib.metadata.version(name) for name in ("transformers", "tokenizers")
        },
    }
    (args.output_dir / "preparation-metadata.json").write_text(
        json.dumps(preparation, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "benchmark_id",
                    "total_records",
                    "labels",
                    "exclusions",
                    "train_validation_normalized_overlap",
                    "protected_test_used",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
