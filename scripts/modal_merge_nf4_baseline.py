"""Preserve the trained NF4 base when exporting a standalone dense BF16 merge."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from tinyseclm_eval.quantization import (
    artifact_sha256,
    finalize_quantization_predictions,
    parsed_quantization_prediction,
    persist_quantization_batch,
    resume_quantization_predictions,
    verified_validation_inputs,
    write_quantization_json,
)
from tinyseclm_training.modal_lora_common import MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ID = "15d25c77f4e10a4dcd1e"
MODEL_DIRECTORY = "qwen2_5_1_5b_attention_all28_nf4_dequant_merged_bf16_v1"
MODEL_SNAPSHOT = f"/cache/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/{MODEL_REVISION}"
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
    .env(
        {
            "PYTHONPATH": "/root",
            "HF_HOME": "/cache/hf",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(ROOT / "packages/core/src/tinyseclm_core", "/root/tinyseclm_core")
    .add_local_dir(ROOT / "packages/evaluation/src/tinyseclm_eval", "/root/tinyseclm_eval")
    .add_local_dir(ROOT / "packages/training/src/tinyseclm_training", "/root/tinyseclm_training")
)
app = modal.App("tinyseclm-nf4-merge-baseline")
benchmark_volume = modal.Volume.from_name("tinyseclm-validation-benchmarks")
adapter_volume = modal.Volume.from_name("tinyseclm-lora-results")
cache_volume = modal.Volume.from_name("tinyseclm-hf-cache")
model_volume = modal.Volume.from_name("tinyseclm-quantization-models", create_if_missing=True)
result_volume = modal.Volume.from_name("tinyseclm-quantization-results", create_if_missing=True)
reference_volume = modal.Volume.from_name("tinyseclm-validation-results")
volumes = {
    "/benchmark": benchmark_volume.with_mount_options(read_only=True),
    "/adapters": adapter_volume.with_mount_options(read_only=True),
    "/cache": cache_volume.with_mount_options(read_only=True),
    "/models": model_volume,
    "/results": result_volume,
    "/reference": reference_volume.with_mount_options(read_only=True),
}


def verify_winning_adapter() -> tuple[dict[str, Any], Path]:
    """Verify every frozen adapter file before loading or merging it."""
    manifest = json.loads((Path("/benchmark") / BENCHMARK_ID / "manifest.json").read_text())
    winner = next(row for row in manifest["models"] if row["run_id"] == "attention_all28")
    path = Path("/adapters") / winner["adapter_relative_path"]
    for name, expected in winner["adapter_files_sha256"].items():
        if artifact_sha256(path / name) != expected:
            raise ValueError(f"winning adapter hash mismatch: {name}")
    return winner, path


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=1800,
    retries=0,
    max_containers=1,
    volumes=volumes,
)
def merge_winning_adapter(launch: dict[str, Any]) -> dict[str, Any]:
    """Dequantize the trained NF4 base before merging; preserve its learned operating point."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    winner, adapter = verify_winning_adapter()
    original_spec = json.loads(
        (Path("/reference") / BENCHMARK_ID / "attention_all28/run-spec.json").read_text()
    )
    base_hashes = original_spec["cache"]["snapshot_files_sha256"]
    for name, digest in base_hashes.items():
        if artifact_sha256(Path(MODEL_SNAPSHOT) / name) != digest:
            raise ValueError("original base cache changed since the winning evaluation")
    output = Path("/models") / MODEL_DIRECTORY
    metadata_path = output / "merge-metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        for name, digest in metadata["files_sha256"].items():
            if artifact_sha256(output / name) != digest:
                raise ValueError("existing merged checkpoint checksum mismatch")
        return metadata
    if output.exists():
        raise FileExistsError("incomplete merge directory; refusing to overwrite")
    set_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_SNAPSHOT,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    # Restore the actual effective base used during QLoRA, then merge without
    # rounding the LoRA update back into NF4 bins.
    model.dequantize()
    if any(p.__class__.__name__ == "Params4bit" for p in model.parameters()):
        raise ValueError("NF4 modules remain after dequantization")
    if hasattr(model.config, "quantization_config"):
        raise ValueError("dense export still advertises a quantized loader")
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    merged = model.merge_and_unload(safe_merge=True)
    merged.requires_grad_(False)
    output.mkdir()
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="4GB")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_SNAPSHOT, local_files_only=True, trust_remote_code=False
    )
    tokenizer.save_pretrained(output)
    metadata = {
        "model_directory": MODEL_DIRECTORY,
        "source_checkpoint_run_id": "attention_all28",
        "source": (
            "pinned base loaded with original NF4 double quantization, dequantized to BF16, "
            "then LoRA merged; prior NF4 error is retained"
        ),
        "model_revision": MODEL_REVISION,
        "adapter_files_sha256": winner["adapter_files_sha256"],
        "base_snapshot_files_sha256": base_hashes,
        "merge_launch_spec": launch,
        "files_sha256": {
            p.name: artifact_sha256(p) for p in sorted(output.iterdir()) if p.is_file()
        },
        "deployment_artifact_bytes": sum(p.stat().st_size for p in output.glob("*.safetensors")),
        "packages": {n: importlib.metadata.version(n) for n in PACKAGES},
        "torch_cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "protected_test_used": False,
        "training_performed": False,
    }
    write_quantization_json(metadata_path, metadata)
    model_volume.commit()
    return metadata


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=5400,
    retries=0,
    max_containers=2,
    scaledown_window=2,
    volumes=volumes,
)
def evaluate_bf16(run_id: str, merged_metadata: dict[str, Any], launch: dict[str, Any]) -> str:
    """Evaluate unmerged BF16+LoRA or standalone merged BF16 using identical batches."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if run_id != "nf4_dequant_merged_bf16":
        raise ValueError("unknown BF16 baseline")
    started = time.monotonic()
    benchmark = Path("/benchmark") / BENCHMARK_ID
    _, rows = verified_validation_inputs(benchmark)
    output = Path("/results") / run_id
    completed = resume_quantization_predictions(
        output,
        {r["example_id"] for r in rows},
        {"launch": launch, "run_id": run_id, "merged_model": merged_metadata},
    )
    if (output / "run-metadata.json").exists():
        return run_id
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_SNAPSHOT, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    pending = []
    for row in rows:
        if row["example_id"] in completed:
            continue
        text = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True
        )
        length = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if length > row["eligibility_token_count"]:
            raise ValueError("tokenizer differs from frozen eligibility")
        pending.append({**row, "text": text, "input_tokens": length})
    pending.sort(key=lambda r: (r["input_tokens"], r["example_id"]))
    path = Path("/models") / MODEL_DIRECTORY
    if run_id == "nf4_dequant_merged_bf16":
        for name, digest in merged_metadata["files_sha256"].items():
            if artifact_sha256(path / name) != digest:
                raise ValueError("merged checkpoint changed before inference")
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    deployment_bytes = merged_metadata["deployment_artifact_bytes"]
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    torch.cuda.synchronize()
    inference_started = time.monotonic()
    previous_seconds = 0.0
    if (output / "progress.json").exists():
        previous_seconds = json.loads((output / "progress.json").read_text())["inference_seconds"]
    for offset in range(0, len(pending), 16):
        batch = pending[offset : offset + 16]
        encoded = tokenizer(
            [r["text"] for r in batch], padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        torch.cuda.synchronize()
        begin = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(
                **encoded, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        torch.cuda.synchronize()
        ms = (time.monotonic() - begin) * 1000
        texts = tokenizer.batch_decode(
            generated[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
        )
        results = [
            {
                **parsed_quantization_prediction(row["example_id"], text),
                "input_tokens": row["input_tokens"],
                "batch_size": len(batch),
                "batch_latency_ms": ms,
                "latency_ms": ms / len(batch),
            }
            for row, text in zip(batch, texts, strict=True)
        ]
        persist_quantization_batch(output, results)
        completed.update({r["example_id"]: r for r in results})
        write_quantization_json(
            output / "progress.json",
            {
                "run_id": run_id,
                "completed": len(completed),
                "total": len(rows),
                "inference_seconds": previous_seconds + time.monotonic() - inference_started,
            },
        )
        if (offset // 16) % 4 == 0 or offset + 16 >= len(pending):
            result_volume.commit()
        if (offset // 16) % 20 == 0:
            print(f"{run_id}: {len(completed)}/5000 predictions")
    digest = finalize_quantization_predictions(benchmark, output, completed)
    metadata = {
        "run_id": run_id,
        "benchmark_id": BENCHMARK_ID,
        "source_checkpoint_run_id": "attention_all28",
        "quantization": "NF4-dequantized BF16 merged",
        "runtime": "transformers",
        "merged": run_id == "nf4_dequant_merged_bf16",
        "deployment_artifact_bytes": deployment_bytes,
        "merge_metadata": merged_metadata,
        "launch_spec": launch,
        "inference_seconds": previous_seconds + time.monotonic() - inference_started,
        "function_seconds": time.monotonic() - started,
        "gpu": torch.cuda.get_device_name(0),
        "torch_cuda_version": torch.version.cuda,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
        "packages": {n: importlib.metadata.version(n) for n in PACKAGES},
        "predictions_sha256": digest,
        "protected_test_used": False,
        "weights_updated": False,
        "latency_definition": (
            "batch generation milliseconds divided by batch size; "
            "throughput, not interactive latency"
        ),
    }
    write_quantization_json(output / "run-metadata.json", metadata)
    result_volume.commit()
    return run_id


def collect_baseline_results() -> dict[str, list[dict[str, Any]]]:
    """Download complete baselines and recompute the established metrics locally."""
    from tinyseclm_eval.comparison import (
        paired_validation_comparisons,
        summarize_validation_predictions,
    )
    from tinyseclm_eval.quantization import compression_quality_checks

    original = (
        ROOT / "artifacts/evaluations/modal-validation5000" / BENCHMARK_ID / "attention_all28"
    )
    runs = {
        "original_nf4_adapter": [
            json.loads(s) for s in (original / "predictions.jsonl").read_text().splitlines()
        ]
    }
    summaries = {"original_nf4_adapter": json.loads((original / "summary.json").read_text())}
    output = ROOT / "artifacts/evaluations/quantization"
    for run_id in ("nf4_dequant_merged_bf16",):
        directory = output / run_id
        directory.mkdir(parents=True, exist_ok=True)
        for filename in ("run-metadata.json", "run-spec.json", "predictions.jsonl"):
            (directory / filename).write_bytes(
                b"".join(result_volume.read_file(f"{run_id}/{filename}"))
            )
        metadata = json.loads((directory / "run-metadata.json").read_text())
        if artifact_sha256(directory / "predictions.jsonl") != metadata["predictions_sha256"]:
            raise ValueError("downloaded baseline checksum mismatch")
        runs[run_id] = [
            json.loads(s) for s in (directory / "predictions.jsonl").read_text().splitlines()
        ]
        summaries[run_id] = summarize_validation_predictions(runs[run_id])
        write_quantization_json(directory / "summary.json", summaries[run_id])
    comparisons = paired_validation_comparisons(runs)
    checks = {
        "merged_vs_original_nf4": compression_quality_checks(
            summaries["original_nf4_adapter"],
            summaries["nf4_dequant_merged_bf16"],
            maximum_loss=0.005,
        ),
    }
    write_quantization_json(
        output / "nf4-merge-baseline-comparison.json",
        {
            "benchmark_id": BENCHMARK_ID,
            "runs": summaries,
            "paired_comparisons": comparisons,
            "checks": checks,
            "passed": all(r["passed"] for r in checks.values()),
        },
    )
    print(
        json.dumps(
            {
                "baseline_checks": checks,
                "metrics": {
                    n: {
                        k: s[k]
                        for k in ("accuracy_all_rows", "f1", "recall", "false_positive_rate")
                    }
                    for n, s in summaries.items()
                },
            },
            indent=2,
        )
    )
    return runs


@app.local_entrypoint()
def main(collect_only: bool = False) -> None:
    """Merge once, evaluate two BF16 representations concurrently, then check parity."""
    if not collect_only:
        local = ROOT / "artifacts/quantization/nf4-merge-baseline-launch.json"
        launch = {
            "benchmark_id": BENCHMARK_ID,
            "source_checkpoint_run_id": "attention_all28",
            "model_revision": MODEL_REVISION,
            "seed": 42,
            "batch_size": 16,
            "decoding": {"do_sample": False, "max_new_tokens": 128},
            "baseline_maximum_loss": 0.005,
            "quantization_maximum_loss": 0.02,
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "script_sha256": artifact_sha256(Path(__file__)),
            "packages": PACKAGES,
        }
        if local.exists():
            previous = json.loads(local.read_text())
            if any(
                previous[k] != launch[k]
                for k in ("script_sha256", "model_revision", "decoding", "batch_size")
            ):
                raise ValueError("existing baseline execution spec differs")
            launch = previous
        else:
            write_quantization_json(local, launch)
        metadata = merge_winning_adapter.remote(launch)
        write_quantization_json(
            ROOT / "artifacts/models" / MODEL_DIRECTORY / "merge-metadata.json", metadata
        )
        for result in evaluate_bf16.starmap(
            [("nf4_dequant_merged_bf16", metadata, launch)], order_outputs=False
        ):
            print(f"Completed {result}")
    collect_baseline_results()
