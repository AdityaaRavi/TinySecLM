"""Stage MeAJOR samples, train five QLoRA variants on Modal, and retrieve results.

Run from the TinySecLM repository after installing Modal and authenticating:
    modal run scripts/modal_lora.py --data-dir /absolute/path/mlx-lora-data \
        --output-dir /absolute/path/modal-lora-results
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

from tinyseclm_training.modal_lora_common import (
    GPU_NAME,
    GPU_SECONDS_LIMIT,
    LISTED_COMPUTE_PER_SECOND,
    MAX_SEQUENCE_LENGTH,
    MAX_STEPS,
    MODEL_ID,
    MODEL_REVISION,
    VARIATIONS,
    estimate_modal_lora_ceiling,
    prepare_modal_lora_data,
    sha256_file,
    summarize_modal_predictions,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_VOLUME_NAME = "tinyseclm-lora-data"
RESULT_VOLUME_NAME = "tinyseclm-lora-results"
CACHE_VOLUME_NAME = "tinyseclm-hf-cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.8.0",
        "transformers==4.57.6",
        "peft==0.18.0",
        "trl==0.26.2",
        "accelerate==1.12.0",
        "bitsandbytes==0.48.2",
        "datasets==4.4.2",
        "pydantic==2.12.5",
    )
    .env(
        {
            "PYTHONPATH": "/root",
            "HF_HOME": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(ROOT / "packages/core/src/tinyseclm_core", "/root/tinyseclm_core")
    .add_local_dir(ROOT / "packages/training/src/tinyseclm_training", "/root/tinyseclm_training")
)

app = modal.App("tinyseclm-lora-sweep")
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
result_volume = modal.Volume.from_name(RESULT_VOLUME_NAME, create_if_missing=True)
cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)


def _load_rows(path: Path, tokenizer: Any) -> tuple[list[dict[str, Any]], int]:
    """Drop examples that would truncate the target; preserve all others exactly."""
    kept: list[dict[str, Any]] = []
    too_long = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            messages = json.loads(line)["messages"]
            token_ids = tokenizer.apply_chat_template(messages, tokenize=True)
            if len(token_ids) > MAX_SEQUENCE_LENGTH:
                too_long += 1
            else:
                kept.append(
                    {
                        "prompt": messages[:2],
                        "completion": [messages[2]],
                        "label": json.loads(messages[2]["content"])["label"],
                        "example_id": hashlib.sha256(messages[1]["content"].encode()).hexdigest(),
                    }
                )
    return kept, too_long


def _generate_predictions(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Use the repository parser and the same deterministic decoding on validation."""
    import torch

    from tinyseclm_core.errors import ModelOutputError
    from tinyseclm_core.parsing import parse_assessment

    predictions: list[dict[str, Any]] = []
    model.eval()
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True
        )
        encoded = tokenizer(prompt, return_tensors="pt").to("cuda")
        started = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        latency_ms = (time.monotonic() - started) * 1000
        raw_output = tokenizer.decode(
            generated[0][encoded["input_ids"].shape[-1] :], skip_special_tokens=True
        )
        try:
            assessment = parse_assessment(raw_output).assessment
            prediction = assessment.label.value
            risk_score = assessment.risk_score
        except ModelOutputError:
            prediction = None
            risk_score = None
        predictions.append(
            {
                "example_id": row["example_id"],
                "label": row["label"],
                "prediction": prediction,
                "parse_valid": prediction is not None,
                "risk_score": risk_score,
                "raw_output": raw_output,
                "latency_ms": latency_ms,
            }
        )
    return predictions


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@app.function(
    image=image,
    gpu=GPU_NAME,
    cpu=2,
    memory=12_288,
    timeout=GPU_SECONDS_LIMIT,
    max_containers=1,
    volumes={
        "/data": data_volume.with_mount_options(read_only=True),
        "/results": result_volume,
        "/cache": cache_volume,
    },
)
def train_variation(
    data_id: str, variation_name: str, git_commit: str, include_baseline: bool = False
) -> dict[str, Any]:
    """Train one bounded QLoRA variant and save its adapter and validation output."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer

    function_started = time.monotonic()
    variation = next(item for item in VARIATIONS if item.name == variation_name)
    data_path = Path("/data") / data_id
    data_manifest = json.loads((data_path / "manifest.json").read_text(encoding="utf-8"))
    if data_manifest["data_id"] != data_id or data_manifest["protected_test_used"]:
        raise ValueError("invalid staged data manifest")
    for name in ("train", "valid"):
        key = "validation" if name == "valid" else "train"
        if sha256_file(data_path / f"{name}.jsonl") != data_manifest["split"][key]["staged_sha256"]:
            raise ValueError(f"staged {name} checksum mismatch")

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_rows, train_dropped = _load_rows(data_path / "train.jsonl", tokenizer)
    valid_rows, valid_dropped = _load_rows(data_path / "valid.jsonl", tokenizer)
    if len(train_rows) < 1_000 or len(valid_rows) < 80:
        raise ValueError("too many staged examples exceed the 1024-token context cap")

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        quantization_config=quantization,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    cache_volume.commit()
    output = Path("/results") / data_id / variation_name
    output.mkdir(parents=True, exist_ok=False)
    if include_baseline:
        base_predictions = _generate_predictions(model, tokenizer, valid_rows)
        baseline_path = output.parent / "base_validation"
        baseline_path.mkdir(parents=True, exist_ok=True)
        _write_json(
            baseline_path / "summary.json",
            summarize_modal_predictions(base_predictions),
        )
        _write_json(
            baseline_path / "run-metadata.json",
            {
                "run_id": "base_validation",
                "data_id": data_id,
                "model": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "source_manifest_sha256": data_manifest["source_manifest_sha256"],
                "prompt_sha256": data_manifest["prompt_sha256"],
                "validation_rows_used": len(valid_rows),
                "quantization": "bitsandbytes NF4 double quantization, bf16 compute",
                "decoding": {"do_sample": False, "max_new_tokens": 128},
                "git_commit": git_commit,
            },
        )
        with (baseline_path / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for prediction in base_predictions:
                handle.write(json.dumps(prediction, sort_keys=True) + "\n")
        result_volume.commit()

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=variation.rank,
        lora_alpha=variation.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(variation.modules),
        layers_to_transform=list(range(variation.first_layer, 28)),
        layers_pattern="layers",
    )
    model = get_peft_model(model, lora)
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("PEFT did not create trainable adapter parameters")
    started = time.monotonic()
    args = SFTConfig(
        output_dir=f"/tmp/tinyseclm-{variation_name}",
        max_steps=MAX_STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        max_length=MAX_SEQUENCE_LENGTH,
        completion_only_loss=True,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=25,
        report_to="none",
        seed=42,
        data_seed=42,
    )
    dataset = Dataset.from_list(
        [{"prompt": row["prompt"], "completion": row["completion"]} for row in train_rows]
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer)
    result = trainer.train()
    training_seconds = time.monotonic() - started
    adapter_dir = output / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    result_volume.commit()

    model.config.use_cache = True
    predictions = _generate_predictions(model, tokenizer, valid_rows)
    summary = summarize_modal_predictions(predictions)
    function_seconds = time.monotonic() - function_started
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction, sort_keys=True) + "\n")
    metadata = {
        "variation": variation_name,
        "adapter_config": {
            "target_modules": list(variation.modules),
            "layers_to_transform": list(range(variation.first_layer, 28)),
            "rank": variation.rank,
            "alpha": variation.alpha,
            "dropout": 0.05,
        },
        "data_id": data_id,
        "source_manifest_sha256": data_manifest["source_manifest_sha256"],
        "prompt_sha256": data_manifest["prompt_sha256"],
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "git_commit": git_commit,
        "quantization": "bitsandbytes NF4 double quantization, bf16 compute",
        "seed": 42,
        "max_steps": MAX_STEPS,
        "train_rows_used": len(train_rows),
        "train_rows_too_long": train_dropped,
        "validation_rows_used": len(valid_rows),
        "validation_rows_too_long": valid_dropped,
        "training_seconds": training_seconds,
        "function_seconds": function_seconds,
        "listed_compute_estimate_usd": round(function_seconds * LISTED_COMPUTE_PER_SECOND, 2),
        "training_loss": result.training_loss,
        "gpu": torch.cuda.get_device_name(0),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
        "packages": {
            package: importlib.metadata.version(package)
            for package in (
                "torch",
                "transformers",
                "trl",
                "peft",
                "bitsandbytes",
                "datasets",
            )
        },
        "adapter_bytes": sum(
            path.stat().st_size for path in adapter_dir.rglob("*") if path.is_file()
        ),
        "decoding": {"do_sample": False, "max_new_tokens": 128},
        "validation_metrics": summary,
    }
    _write_json(output / "run-metadata.json", metadata)
    _write_json(output / "summary.json", summary)
    result_volume.commit()
    files = [
        str(path.relative_to(Path("/results"))) for path in output.rglob("*") if path.is_file()
    ]
    if include_baseline:
        files += [
            str(path.relative_to(Path("/results")))
            for path in (output.parent / "base_validation").rglob("*")
            if path.is_file()
        ]
    return {"variation": variation_name, "metrics": summary, "files": files}


@app.local_entrypoint()
def main(data_dir: str, output_dir: str, variation: str = "all", stage_only: bool = False) -> None:
    """Prepare once, upload only train/validation samples, then run serial jobs."""
    selected = [item.name for item in VARIATIONS] if variation == "all" else [variation]
    if any(name not in {item.name for item in VARIATIONS} for name in selected):
        raise ValueError(f"unknown variation: {variation}")
    ceiling = estimate_modal_lora_ceiling(len(selected))
    if ceiling > 20:
        raise ValueError(f"configured listed-price ceiling ${ceiling} exceeds $20")
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tinyseclm-modal-") as temporary:
        staged_path = Path(temporary)
        manifest = prepare_modal_lora_data(Path(data_dir).expanduser().resolve(), staged_path)
        current_prompt = sha256_file(ROOT / "configs/prompts/phishing_binary_v1.txt")
        if manifest["prompt_sha256"] != current_prompt:
            raise ValueError("staged SFT prompt differs from the current versioned prompt")
        data_id = manifest["data_id"]
        print(f"Staged {data_id}; max listed compute for this invocation: ${ceiling:.2f}")
        with data_volume.batch_upload(force=True) as batch:
            for name in ("train.jsonl", "valid.jsonl", "manifest.json"):
                batch.put_file(staged_path / name, f"/{data_id}/{name}")
    if stage_only:
        print("Data uploaded. No GPU job submitted.")
        return
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    comparisons: list[dict[str, Any]] = []
    for index, name in enumerate(selected):
        print(f"Starting {name} ({index + 1}/{len(selected)})")
        result = train_variation.remote(data_id, name, git_commit, index == 0)
        for remote_path in result["files"]:
            local_path = output_path / remote_path
            local_path.parent.mkdir(parents=True, exist_ok=True)
            with local_path.open("wb") as handle:
                for chunk in result_volume.read_file(remote_path):
                    handle.write(chunk)
        print(f"Completed {name}: {result['metrics']['f1']:.3f} validation F1")
        comparisons.append({"variation": name, **result["metrics"]})
    ranked = sorted(comparisons, key=lambda item: (-item["f1"], item["false_positive_rate"]))
    baseline_summary_path = output_path / data_id / "base_validation" / "summary.json"
    comparison_path = output_path / data_id / "comparison.json"
    comparison_path.write_text(
        json.dumps(
            {
                "data_id": data_id,
                "ranked_on": "validation_f1_then_false_positive_rate",
                "selected_variation": ranked[0]["variation"],
                "base_validation": (
                    json.loads(baseline_summary_path.read_text())
                    if baseline_summary_path.exists()
                    else None
                ),
                "runs": ranked,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Adapters and validation results saved under {output_path / data_id}")
