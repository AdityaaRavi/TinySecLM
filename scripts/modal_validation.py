"""Evaluate six frozen checkpoints in parallel on the immutable validation benchmark."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from tinyseclm_training.modal_lora_common import MODEL_ID, MODEL_REVISION, sha256_file

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_SECONDS = 5400
LISTED_COMPUTE_PER_SECOND = 0.000222 + 2 * 0.0000131 + 12 * 0.00000222
PACKAGES = {
    "torch": "2.8.0",
    "transformers": "4.57.6",
    "peft": "0.18.0",
    "accelerate": "1.12.0",
    "bitsandbytes": "0.48.2",
    "pydantic": "2.12.5",
}
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(*[f"{name}=={version}" for name, version in PACKAGES.items()])
    .env({"PYTHONPATH": "/root", "HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(ROOT / "packages/core/src/tinyseclm_core", "/root/tinyseclm_core")
    .add_local_dir(ROOT / "packages/training/src/tinyseclm_training", "/root/tinyseclm_training")
)
app = modal.App("tinyseclm-validation5000")
benchmark_volume = modal.Volume.from_name("tinyseclm-validation-benchmarks", create_if_missing=True)
results_volume = modal.Volume.from_name("tinyseclm-validation-results", create_if_missing=True)
adapter_volume = modal.Volume.from_name("tinyseclm-lora-results")
cache_volume = modal.Volume.from_name("tinyseclm-hf-cache")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


@app.function(
    image=image, cpu=2, memory=12288, timeout=1800, retries=0, volumes={"/cache": cache_volume}
)
def prepare_model_cache() -> dict[str, Any]:
    """Populate one pinned snapshot before parallel read-only GPU consumers start."""
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
        )
    )
    hashes = {
        str(item.relative_to(path)): sha256_file(item)
        for item in sorted(path.iterdir())
        if item.is_file()
    }
    cache_volume.commit()
    return {"snapshot_path": str(path), "snapshot_files_sha256": hashes}


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=12288,
    timeout=TIMEOUT_SECONDS,
    retries=0,
    max_containers=6,
    scaledown_window=2,
    volumes={
        "/benchmark": benchmark_volume.with_mount_options(read_only=True),
        "/adapters": adapter_volume.with_mount_options(read_only=True),
        "/cache": cache_volume.with_mount_options(read_only=True),
        "/results": results_volume,
    },
)
def evaluate_checkpoint(
    benchmark_id: str, run_id: str, batch_size: int, cache: dict[str, Any]
) -> dict[str, Any]:
    """Resume completed batches, never train, and persist only normalized predictions."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    from tinyseclm_core.errors import ModelOutputError
    from tinyseclm_core.parsing import parse_assessment

    started = time.monotonic()
    benchmark_dir = Path("/benchmark") / benchmark_id
    manifest = json.loads((benchmark_dir / "manifest.json").read_text())
    launch_spec = json.loads((benchmark_dir / "launch-spec.json").read_text())
    if manifest["benchmark_id"] != benchmark_id or manifest["protected_test_used"]:
        raise ValueError("invalid benchmark identity or protected test usage")
    for filename, expected in manifest["files_sha256"].items():
        if sha256_file(benchmark_dir / filename) != expected:
            raise ValueError(f"benchmark checksum mismatch: {filename}")
    frozen_model = next(item for item in manifest["models"] if item["run_id"] == run_id)
    if batch_size != launch_spec["batch_size"]:
        raise ValueError("batch size differs from frozen launch specification")
    output = Path("/results") / benchmark_id / run_id
    output.mkdir(parents=True, exist_ok=True)
    spec = {"launch": launch_spec, "model": frozen_model, "cache": cache}
    spec_path = output / "run-spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("refusing to change an existing evaluation specification")
    if (output / "run-metadata.json").exists():
        return {
            "run_id": run_id,
            "files": [
                str(p.relative_to(Path("/results"))) for p in output.iterdir() if p.is_file()
            ],
        }
    _write_json(spec_path, spec)
    results_volume.commit()

    adapter_path = None
    if "adapter_relative_path" in frozen_model:
        adapter_path = Path("/adapters") / frozen_model["adapter_relative_path"]
        for filename, expected in frozen_model["adapter_files_sha256"].items():
            if sha256_file(adapter_path / filename) != expected:
                raise ValueError(f"frozen adapter checksum mismatch: {run_id}/{filename}")
    snapshot = Path(cache["snapshot_path"])
    for filename, expected in cache["snapshot_files_sha256"].items():
        if sha256_file(snapshot / filename) != expected:
            raise ValueError(f"base snapshot checksum mismatch: {filename}")

    rows = [json.loads(line) for line in (benchmark_dir / "inputs.jsonl").read_text().splitlines()]
    expected_ids = {row["example_id"] for row in rows}
    if len(rows) != manifest["total_records"] or len(expected_ids) != len(rows):
        raise ValueError("invalid benchmark size or duplicate input IDs")
    completed: dict[str, dict[str, Any]] = {}
    batches = output / "batches"
    batches.mkdir(exist_ok=True)
    for path in sorted(batches.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["example_id"] in completed or row["example_id"] not in expected_ids:
                raise ValueError("duplicate or unexpected persisted prediction")
            completed[row["example_id"]] = row

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    pending = []
    for row in rows:
        if row["example_id"] in completed:
            continue
        if [message["role"] for message in row["messages"]] != ["system", "user"]:
            raise ValueError("inference input includes an unexpected role or an assistant target")
        text = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True
        )
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(tokens) > row["eligibility_token_count"] or len(tokens) > 1024:
            raise ValueError("pinned runtime tokenizer violates frozen eligibility")
        pending.append({**row, "text": text, "prompt_tokens": len(tokens)})
    pending.sort(key=lambda row: (row["prompt_tokens"], row["example_id"]))
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    model.config.use_cache = True
    if any(parameter.requires_grad for parameter in model.parameters()):
        model.requires_grad_(False)
    torch.cuda.synchronize()
    inference_started = time.monotonic()
    batch_number = len(list(batches.glob("*.jsonl")))
    previous_elapsed = 0.0
    progress_path = output / "progress.json"
    if progress_path.exists():
        previous_elapsed = json.loads(progress_path.read_text()).get("inference_seconds", 0.0)
    print(
        f"{run_id}: {len(completed)}/{len(rows)} predictions already persisted; batch={batch_size}"
    )
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset : offset + batch_size]
        encoded = tokenizer(
            [row["text"] for row in batch],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")
        torch.cuda.synchronize()
        batch_started = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(
                **encoded, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        torch.cuda.synchronize()
        batch_ms = (time.monotonic() - batch_started) * 1000
        suffixes = generated[:, encoded["input_ids"].shape[1] :]
        outputs = tokenizer.batch_decode(suffixes, skip_special_tokens=True)
        predictions = []
        for row, raw_output in zip(batch, outputs, strict=True):
            warnings: list[str] = []
            try:
                parsed = parse_assessment(raw_output)
                prediction = parsed.assessment.label.value
                risk_score = parsed.assessment.risk_score
                warnings = list(parsed.warnings)
            except ModelOutputError:
                prediction = risk_score = None
            result = {
                "example_id": row["example_id"],
                "prediction": prediction,
                "parse_valid": prediction is not None,
                "risk_score": risk_score,
                "raw_output": raw_output,
                "parsing_warnings": warnings,
                "input_tokens": row["prompt_tokens"],
                "batch_size": len(batch),
                "batch_latency_ms": batch_ms,
                "latency_ms": batch_ms / len(batch),
            }
            predictions.append(result)
            completed[row["example_id"]] = result
        path = batches / f"{batch_number:06d}.jsonl"
        if path.exists():
            raise FileExistsError("refusing to overwrite a prediction batch")
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions))
        temporary.replace(path)
        batch_number += 1
        elapsed = previous_elapsed + time.monotonic() - inference_started
        _write_json(
            progress_path,
            {
                "run_id": run_id,
                "completed": len(completed),
                "total": len(rows),
                "inference_seconds": elapsed,
            },
        )
        if batch_number % 4 == 0 or offset + batch_size >= len(pending):
            results_volume.commit()
        if batch_number % 20 == 0:
            print(f"{run_id}: {len(completed)}/{len(rows)} persisted predictions")

    if completed.keys() != expected_ids:
        raise ValueError("missing predictions at evaluation completion")
    # Ground truth is joined only after generation; it was never a model input.
    labels = {
        row["example_id"]: row["label"]
        for row in (
            json.loads(line) for line in (benchmark_dir / "labels.jsonl").read_text().splitlines()
        )
    }
    if labels.keys() != expected_ids:
        raise ValueError("ground-truth IDs differ from input IDs")
    with (output / "predictions.jsonl").open("w") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    {**completed[row["example_id"]], "label": labels[row["example_id"]]},
                    sort_keys=True,
                )
                + "\n"
            )
    metadata = {
        "run_id": run_id,
        "benchmark_id": benchmark_id,
        "dataset_split": "validation",
        "total_records": len(rows),
        "protected_test_used": False,
        "weights_updated": False,
        "model": frozen_model,
        "launch_spec": launch_spec,
        "gpu": torch.cuda.get_device_name(0),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
        "inference_seconds": previous_elapsed + time.monotonic() - inference_started,
        "function_seconds_this_invocation": time.monotonic() - started,
        "listed_compute_estimate_this_invocation_usd": (time.monotonic() - started)
        * LISTED_COMPUTE_PER_SECOND,
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "attention_implementation": model.config._attn_implementation,
        "latency_definition": (
            "batch GPU generation time divided by batch rows; throughput, not interactive latency"
        ),
        "predictions_sha256": sha256_file(output / "predictions.jsonl"),
        "run_spec_sha256": sha256_file(spec_path),
    }
    _write_json(output / "run-metadata.json", metadata)
    results_volume.commit()
    print(f"{run_id}: complete ({len(rows)} predictions)")
    return {
        "run_id": run_id,
        "files": [str(p.relative_to(Path("/results"))) for p in output.iterdir() if p.is_file()],
    }


def collect_validation_results(output: Path, manifest: dict[str, Any]) -> None:
    """Download completed runs and calculate comparable metrics locally."""
    from tinyseclm_eval.comparison import (
        paired_validation_comparisons,
        summarize_validation_predictions,
    )

    benchmark_id = manifest["benchmark_id"]
    runs: dict[str, list[dict[str, Any]]] = {}
    summaries = []
    for model in manifest["models"]:
        run_id = model["run_id"]
        directory = output / benchmark_id / run_id
        for name in ("predictions.jsonl", "run-metadata.json", "run-spec.json"):
            remote = f"{benchmark_id}/{run_id}/{name}"
            directory.mkdir(parents=True, exist_ok=True)
            try:
                data = b"".join(results_volume.read_file(remote))
            except (FileNotFoundError, modal.exception.NotFoundError):
                continue
            (directory / name).write_bytes(data)
        metadata_path = directory / "run-metadata.json"
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text())
        if sha256_file(directory / "predictions.jsonl") != metadata["predictions_sha256"]:
            raise ValueError("downloaded prediction checksum mismatch")
        records = [
            json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()
        ]
        if len(records) != manifest["total_records"] or len(
            {row["example_id"] for row in records}
        ) != len(records):
            raise ValueError("incomplete or duplicate result rows")
        summary = summarize_validation_predictions(records)
        _write_json(directory / "summary.json", summary)
        runs[run_id] = records
        summaries.append(
            {
                "run_id": run_id,
                "adapted_layers": model["adapted_layers"],
                "projection_group": model["projection_group"],
                **summary,
            }
        )
    if not summaries:
        return
    eligible = [
        row
        for row in summaries
        if row["run_id"] != "base" and row["valid_structured_output_rate"] == 1.0
    ]
    ranked = sorted(
        eligible, key=lambda row: (-row["f1"], row["false_positive_rate"], row["run_id"])
    )
    _write_json(
        output / benchmark_id / "comparison.json",
        {
            "benchmark_id": benchmark_id,
            "complete": len(runs) == len(manifest["models"]),
            "selection_policy": (
                "adapters with 100% valid output; validation F1 then FPR then run ID"
            ),
            "selected_variation": ranked[0]["run_id"]
            if ranked and len(runs) == len(manifest["models"])
            else None,
            "runs": summaries,
        },
    )
    _write_json(
        output / benchmark_id / "paired-comparisons.json", paired_validation_comparisons(runs)
    )
    print(
        f"Saved {len(runs)}/{len(manifest['models'])} model summaries under {output / benchmark_id}"
    )


@app.local_entrypoint()
def main(
    benchmark_dir: str = "artifacts/processed/meajor-validation5000-v1",
    output_dir: str = "artifacts/evaluations/modal-validation5000",
    batch_size: int = 16,
    collect_only: bool = False,
) -> None:
    """Stage once and map six model evaluations to independent L4 containers."""
    benchmark_path = (ROOT / benchmark_dir).resolve()
    output = (ROOT / output_dir).resolve()
    manifest = json.loads((benchmark_path / "manifest.json").read_text())
    if collect_only:
        collect_validation_results(output, manifest)
        return
    if not 1 <= batch_size <= 16:
        raise ValueError("batch size must be between 1 and 16")
    if manifest["total_records"] != 5000 or manifest["labels"] != {
        "benign": 2500,
        "phishing": 2500,
    }:
        raise ValueError("expected the frozen balanced validation-5000 benchmark")
    if len(manifest["models"]) != 6 or manifest["protected_test_used"]:
        raise ValueError("expected six checkpoints and no protected test data")
    ceiling = len(manifest["models"]) * TIMEOUT_SECONDS * LISTED_COMPUTE_PER_SECOND
    if ceiling > 20:
        raise ValueError("configured listed GPU function ceiling exceeds $20")
    print(
        f"Six parallel L4 jobs; listed GPU/CPU/RAM timeout ceiling ${ceiling:.2f}; "
        "excludes cache preparation/build/storage"
    )
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    spec = {
        "benchmark_id": manifest["benchmark_id"],
        "manifest_sha256": sha256_file(benchmark_path / "manifest.json"),
        "git_commit": git_commit,
        "script_sha256": sha256_file(Path(__file__)),
        "working_diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)
        ).hexdigest(),
        "batch_size": batch_size,
        "batch_order": "ascending unpadded prompt length then example ID",
        "decoding": {"do_sample": False, "max_new_tokens": 128},
        "seed": 42,
        "quantization": "bitsandbytes NF4 double quantization, bf16 compute",
        "prompt_sha256": manifest["prompt_sha256"],
        "packages": PACKAGES,
        "selection_policy": "adapters with 100% valid output; validation F1 then FPR then run ID",
    }
    spec_path = benchmark_path / "launch-spec.json"
    if spec_path.exists():
        prior = json.loads(spec_path.read_text())
        if any(
            prior[key] != spec[key]
            for key in (
                "benchmark_id",
                "manifest_sha256",
                "batch_size",
                "decoding",
                "quantization",
                "script_sha256",
            )
        ):
            raise ValueError(
                "existing launch specification is incompatible; refusing changed inference"
            )
        spec = prior
    else:
        _write_json(spec_path, spec)
    with benchmark_volume.batch_upload(force=True) as upload:
        for filename in (
            "inputs.jsonl",
            "labels.jsonl",
            "manifest.json",
            "preparation-metadata.json",
            "launch-spec.json",
        ):
            upload.put_file(benchmark_path / filename, f"/{manifest['benchmark_id']}/{filename}")
    cache = prepare_model_cache.remote()
    errors = []
    arguments = [
        (manifest["benchmark_id"], model["run_id"], batch_size, cache)
        for model in manifest["models"]
    ]
    for result in evaluate_checkpoint.starmap(
        arguments, order_outputs=False, return_exceptions=True
    ):
        if isinstance(result, BaseException):
            errors.append(str(result))
            print(f"Evaluation failed: {type(result).__name__}: {result}")
        else:
            print(f"Completed remote evaluation: {result['run_id']}")
    collect_validation_results(output, manifest)
    if errors:
        raise RuntimeError(
            f"{len(errors)} evaluation(s) failed; completed predictions preserved: {errors}"
        )
