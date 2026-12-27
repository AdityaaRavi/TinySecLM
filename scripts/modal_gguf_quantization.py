"""Gate a BF16 GGUF baseline, then quantize and evaluate nine formats in parallel."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal
from modal_quantization_image import CPP_REVISION, CPP_ROOT, image

from tinyseclm_eval.quantization import (
    artifact_sha256,
    compression_quality_checks,
    finalize_quantization_predictions,
    parsed_quantization_prediction,
    persist_quantization_batch,
    resume_quantization_predictions,
    verified_validation_inputs,
    write_quantization_json,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ID = "15d25c77f4e10a4dcd1e"
MODEL_DIRECTORY = "qwen2_5_1_5b_attention_all28_nf4_dequant_merged_bf16_v1"
FORMATS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "IQ3_S", "IQ2_M", "IQ2_XS", "IQ1_M")
SERVER_SETTINGS = {
    "parallel": 16,
    "ctx_size": 18432,
    "batch_size": 2048,
    "ubatch_size": 512,
    "flash_attention": "on",
    "kv_cache_type": "f16",
    "threads": 2,
}
REQUEST_SETTINGS = {
    "n_predict": 128,
    "temperature": 0.0,
    "seed": 42,
    "cache_prompt": False,
    "samplers": ["temperature"],
    "repeat_penalty": 1.0,
    "repeat_last_n": 0,
    "return_tokens": True,
    "stream": False,
}
app = modal.App("tinyseclm-gguf-quantization")
benchmark_volume = modal.Volume.from_name("tinyseclm-validation-benchmarks")
model_volume = modal.Volume.from_name("tinyseclm-quantization-models")
result_volume = modal.Volume.from_name("tinyseclm-quantization-results")
calibration_volume = modal.Volume.from_name(
    "tinyseclm-quantization-calibration", create_if_missing=True
)
volumes = {
    "/models": model_volume,
    "/results": result_volume,
    "/benchmark": benchmark_volume.with_mount_options(read_only=True),
    "/calibration": calibration_volume.with_mount_options(read_only=True),
}


def _version() -> dict[str, Any]:
    return {
        "llama_cpp_revision": CPP_REVISION,
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "tokenizers", "numpy", "gguf", "httpx")
        },
        "server_version": subprocess.check_output(
            [f"{CPP_ROOT}/build/bin/llama-server", "--version"], text=True, stderr=subprocess.STDOUT
        ),
    }


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=1800,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes=volumes,
)
def prepare_gguf_and_importance_matrix() -> dict[str, Any]:
    """Convert the verified BF16 merge and calibrate only on frozen training inputs."""
    from transformers import AutoTokenizer

    source = Path("/models") / MODEL_DIRECTORY
    merged = json.loads((source / "merge-metadata.json").read_text())
    for name, digest in merged["files_sha256"].items():
        if artifact_sha256(source / name) != digest:
            raise ValueError("BF16 merge checksum changed before GGUF conversion")
    calibration = Path("/calibration")
    cal = json.loads((calibration / "manifest.json").read_text())
    if (
        cal["split"] != "train"
        or cal["protected_test_used"]
        or cal["validation_used_for_calibration"]
    ):
        raise ValueError("importance calibration must use training records only")
    if artifact_sha256(calibration / "inputs.jsonl") != cal["inputs_sha256"]:
        raise ValueError("calibration checksum mismatch")
    directory = Path("/models/gguf")
    directory.mkdir(exist_ok=True)
    metadata_path = directory / "preparation.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        for name, digest in metadata["files_sha256"].items():
            if artifact_sha256(directory / name) != digest:
                raise ValueError("existing GGUF preparation checksum mismatch")
        return metadata
    gguf = directory / "attention_all28.BF16.gguf"
    if not gguf.exists():
        subprocess.run(
            [
                sys.executable,
                f"{CPP_ROOT}/convert_hf_to_gguf.py",
                str(source),
                "--outfile",
                str(gguf),
                "--outtype",
                "bf16",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    tokenizer = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    rows = [json.loads(s) for s in (calibration / "inputs.jsonl").read_text().splitlines()]
    if len(rows) != 256 or any(
        [m["role"] for m in r["messages"]] != ["system", "user"] for r in rows
    ):
        raise ValueError("invalid calibration inputs or assistant targets present")
    text = "\n".join(
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        for r in rows
    )
    text_path = directory / "calibration-train.txt"
    text_path.write_text(text)
    importance = directory / "importance.gguf"
    command = [
        f"{CPP_ROOT}/build/bin/llama-imatrix",
        "-m",
        str(gguf),
        "-f",
        str(text_path),
        "-o",
        str(importance),
        "-ngl",
        "99",
        "-c",
        "512",
        "--chunks",
        "-1",
        "--parse-special",
        "--no-ppl",
        "--batch-size",
        "512",
        "--ubatch-size",
        "512",
        "-t",
        "2",
        "--log-disable",
    ]
    with (directory / "importance-build.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=log)
    metadata = {
        "source_checkpoint_run_id": "attention_all28",
        "source_merge": merged,
        "quantization_source": (
            "BF16 GGUF from the faithful NF4-dequantized base plus merged LoRA; "
            "original training-base quantization error is retained"
        ),
        "calibration": cal,
        "imatrix_command": command,
        "calibration_hf_tokens": len(tokenizer(text, add_special_tokens=False)["input_ids"]),
        "files_sha256": {p.name: artifact_sha256(p) for p in (gguf, importance, text_path)},
        "runtime": _version(),
        "protected_test_used": False,
    }
    write_quantization_json(metadata_path, metadata)
    model_volume.commit()
    return metadata


def _observed_gpu_bytes() -> int:
    process = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return max(int(line.strip()) for line in process.stdout.splitlines()) * 1024 * 1024


async def _completion(client: Any, row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    started = time.monotonic()
    response = await client.post(
        "/completion", json={**REQUEST_SETTINGS, "prompt": row["token_ids"]}
    )
    response.raise_for_status()
    payload = response.json()
    tokens = payload["tokens"]
    raw = tokenizer.decode(tokens, skip_special_tokens=True)
    return {
        **parsed_quantization_prediction(row["example_id"], raw),
        "latency_ms": (time.monotonic() - started) * 1000,
        "input_tokens": len(row["token_ids"]),
        "output_tokens": len(tokens),
        "native_timings": payload.get("timings", {}),
        "stop_type": payload.get("stop_type"),
    }


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=5400,
    retries=0,
    max_containers=9,
    scaledown_window=2,
    volumes=volumes,
)
def evaluate_gguf(format_name: str, preparation: dict[str, Any], launch: dict[str, Any]) -> str:
    """Quantize independently from BF16, then run the frozen cohort through native CUDA."""
    import httpx
    from transformers import AutoTokenizer

    if format_name != "BF16" and format_name not in launch["formats"]:
        raise ValueError("unsupported quantization format")
    started = time.monotonic()
    run_id = "gguf_" + format_name
    directory = Path("/models/gguf")
    source = directory / "attention_all28.BF16.gguf"
    for filename, digest in preparation["files_sha256"].items():
        if artifact_sha256(directory / filename) != digest:
            raise ValueError("quantization source or calibration changed")
    target = directory / f"attention_all28.{format_name}.gguf"
    output = Path("/results") / run_id
    benchmark = Path("/benchmark") / BENCHMARK_ID
    _, rows = verified_validation_inputs(benchmark)
    spec = {"run_id": run_id, "launch": launch, "preparation": preparation}
    completed = resume_quantization_predictions(output, {r["example_id"] for r in rows}, spec)
    if (output / "run-metadata.json").exists():
        return run_id
    if format_name != "BF16":
        artifact_metadata = target.with_suffix(".metadata.json")
        if artifact_metadata.exists():
            existing = json.loads(artifact_metadata.read_text())
            if artifact_sha256(target) != existing["artifact_sha256"]:
                raise ValueError("quantized artifact changed")
        else:
            if target.exists():
                raise FileExistsError("incomplete quantized output; refusing overwrite")
            command = [
                f"{CPP_ROOT}/build/bin/llama-quantize",
                "--imatrix",
                str(directory / "importance.gguf"),
                str(source),
                str(target),
                format_name,
                "2",
            ]
            with (output / "quantization-build.log").open("w") as log:
                subprocess.run(command, check=True, stdout=log, stderr=log)
            write_quantization_json(
                artifact_metadata,
                {
                    "format": format_name,
                    "artifact_sha256": artifact_sha256(target),
                    "source_sha256": artifact_sha256(source),
                    "importance_sha256": artifact_sha256(directory / "importance.gguf"),
                    "command": command,
                    "runtime": _version(),
                },
            )
            model_volume.commit()
    target_hash = artifact_sha256(target)
    tokenizer = AutoTokenizer.from_pretrained(
        Path("/models") / MODEL_DIRECTORY, local_files_only=True, trust_remote_code=False
    )
    pending = []
    for row in rows:
        if row["example_id"] in completed:
            continue
        text = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True
        )
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(tokens) > row["eligibility_token_count"]:
            raise ValueError("tokenizer violates frozen eligibility")
        pending.append({"example_id": row["example_id"], "token_ids": tokens})
    pending.sort(key=lambda r: (len(r["token_ids"]), r["example_id"]))
    command = [
        f"{CPP_ROOT}/build/bin/llama-server",
        "-m",
        str(target),
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "-ngl",
        "99",
        "--parallel",
        "16",
        "--ctx-size",
        "18432",
        "--batch-size",
        "2048",
        "--ubatch-size",
        "512",
        "--flash-attn",
        "on",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--threads",
        "2",
        "--log-disable",
    ]
    execution_sha256 = artifact_sha256(Path(__file__))
    error_path = Path("/tmp/native-server-errors.log")
    error_log = error_path.open("w")
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=error_log)
    observed_gpu = 0
    previous_seconds = 0.0
    if (output / "progress.json").exists():
        previous_seconds = json.loads((output / "progress.json").read_text())["inference_seconds"]
    try:
        with httpx.Client(base_url="http://127.0.0.1:8080", timeout=2.0) as health:
            deadline = time.monotonic() + 120
            while True:
                if server.poll() is not None:
                    raise RuntimeError(
                        f"native server exited before ready with code {server.returncode}"
                    )
                try:
                    if health.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("native server did not become healthy")
                time.sleep(0.2)
            # Verify vocabulary numbering on a synthetic fixture, not a benchmark example.
            fixture = (
                "<|im_start|>user\nSynthetic tokenizer fixture.<|im_end|>\n<|im_start|>assistant\n"
            )
            response = health.post(
                "/tokenize", json={"content": fixture, "add_special": False, "parse_special": True}
            )
            response.raise_for_status()
            if (
                response.json()["tokens"]
                != tokenizer(fixture, add_special_tokens=False)["input_ids"]
            ):
                raise ValueError("GGUF and Hugging Face tokenizer vocabularies differ")
        inference_started = time.monotonic()

        async def infer() -> None:
            nonlocal observed_gpu
            async with httpx.AsyncClient(
                base_url="http://127.0.0.1:8080",
                timeout=180.0,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=0),
            ) as client:
                for offset in range(0, len(pending), 16):
                    batch = pending[offset : offset + 16]
                    predictions = await asyncio.gather(
                        *[_completion(client, r, tokenizer) for r in batch]
                    )
                    persist_quantization_batch(output, predictions)
                    completed.update({r["example_id"]: r for r in predictions})
                    elapsed = previous_seconds + time.monotonic() - inference_started
                    write_quantization_json(
                        output / "progress.json",
                        {
                            "run_id": run_id,
                            "completed": len(completed),
                            "total": len(rows),
                            "inference_seconds": elapsed,
                        },
                    )
                    if (offset // 16) % 4 == 0 or offset + 16 >= len(pending):
                        await result_volume.commit.aio()
                    if (offset // 16) % 20 == 0:
                        observed_gpu = max(observed_gpu, _observed_gpu_bytes())
                        print(f"{run_id}: {len(completed)}/5000 predictions")

        asyncio.run(infer())
        inference_seconds = previous_seconds + time.monotonic() - inference_started
        observed_gpu = max(observed_gpu, _observed_gpu_bytes())
    except Exception as exc:
        write_quantization_json(
            output / f"failure-{execution_sha256[:12]}.json",
            {
                "exception_type": type(exc).__name__,
                "server_exit_code_before_cleanup": server.poll(),
                "completed": len(completed),
                "execution_source_sha256": execution_sha256,
            },
        )
        (output / f"server-errors-{execution_sha256[:12]}.log").write_text(error_path.read_text())
        result_volume.commit()
        raise
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        error_log.close()
    if artifact_sha256(target) != target_hash:
        raise ValueError("model artifact changed during evaluation")
    digest = finalize_quantization_predictions(benchmark, output, completed)
    write_quantization_json(
        output / "run-metadata.json",
        {
            "run_id": run_id,
            "benchmark_id": BENCHMARK_ID,
            "source_checkpoint_run_id": "attention_all28",
            "quantization": format_name,
            "runtime": "llama.cpp CUDA",
            "llama_cpp_revision": CPP_REVISION,
            "deployment_artifact_bytes": target.stat().st_size,
            "artifact_sha256": target_hash,
            "artifact_remote_path": f"gguf/{target.name}",
            "source_bf16_sha256": artifact_sha256(source),
            "imatrix_sha256": artifact_sha256(directory / "importance.gguf"),
            "server_command": command,
            "server_settings": SERVER_SETTINGS,
            "request_settings": REQUEST_SETTINGS,
            "http_transport": "loopback HTTP; concurrency 16; keep-alive pool disabled",
            "execution_source_sha256": execution_sha256,
            "tokenization": "verified HF token IDs; numeric prompts and HF output decoding",
            "inference_seconds": inference_seconds,
            "function_seconds": time.monotonic() - started,
            "peak_observed_gpu_used_bytes": observed_gpu,
            "gpu": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
            ).strip(),
            "gpu_memory_definition": "nvidia-smi device memory.used sampled every 320 predictions",
            "latency_definition": (
                "per-request elapsed time at concurrency 16; not phone/single-request latency"
            ),
            "runtime_versions": _version(),
            "launch_spec": launch,
            "predictions_sha256": digest,
            "protected_test_used": False,
            "weights_updated": False,
        },
    )
    result_volume.commit()
    return run_id


def collect(run_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Download only completed prediction/metadata files; weights remain in the model Volume."""
    from tinyseclm_eval.comparison import summarize_validation_predictions

    output = ROOT / "artifacts/evaluations/quantization"
    runs = {}
    for run_id in run_ids:
        directory = output / run_id
        directory.mkdir(parents=True, exist_ok=True)
        for filename in ("run-metadata.json", "run-spec.json", "predictions.jsonl"):
            (directory / filename).write_bytes(
                b"".join(result_volume.read_file(f"{run_id}/{filename}"))
            )
        metadata = json.loads((directory / "run-metadata.json").read_text())
        if artifact_sha256(directory / "predictions.jsonl") != metadata["predictions_sha256"]:
            raise ValueError("downloaded quantization predictions checksum mismatch")
        rows = [json.loads(s) for s in (directory / "predictions.jsonl").read_text().splitlines()]
        if len(rows) != 5000 or len({r["example_id"] for r in rows}) != 5000:
            raise ValueError("incomplete or duplicate quantization predictions")
        runs[run_id] = rows
        write_quantization_json(directory / "summary.json", summarize_validation_predictions(rows))
    return runs


def compare_and_select(formats: tuple[str, ...] = FORMATS) -> dict[str, Any]:
    """Select the smallest measured artifact satisfying the predeclared whole-path budget."""
    from tinyseclm_eval.comparison import paired_validation_comparisons

    root = ROOT / "artifacts/evaluations/quantization"
    original = (
        ROOT / "artifacts/evaluations/modal-validation5000" / BENCHMARK_ID / "attention_all28"
    )
    names = [
        "bf16_adapter",
        "merged_bf16",
        "nf4_dequant_merged_bf16",
        "gguf_BF16",
        *["gguf_" + f for f in formats],
    ]
    summaries = {n: json.loads((root / n / "summary.json").read_text()) for n in names}
    summaries["original_nf4_adapter"] = json.loads((original / "summary.json").read_text())
    candidates = []
    for name in ["gguf_" + f for f in formats]:
        metadata = json.loads((root / name / "run-metadata.json").read_text())
        gates = {
            reference: compression_quality_checks(
                summaries[reference], summaries[name], maximum_loss=0.02
            )
            for reference in ("original_nf4_adapter", "nf4_dequant_merged_bf16", "gguf_BF16")
        }
        candidates.append(
            {
                "run_id": name,
                "quantization": metadata["quantization"],
                "deployment_artifact_bytes": metadata["deployment_artifact_bytes"],
                "artifact_sha256": metadata["artifact_sha256"],
                "artifact_remote_path": metadata["artifact_remote_path"],
                "passed": all(g["passed"] for g in gates.values()),
                "checks": gates,
                "metrics": summaries[name],
            }
        )
    accepted = sorted(
        (c for c in candidates if c["passed"]),
        key=lambda r: (r["deployment_artifact_bytes"], -r["metrics"]["f1"], r["run_id"]),
    )
    result = {
        "benchmark_id": BENCHMARK_ID,
        "complete": True,
        "selection_policy": (
            "smallest artifact within 0.02 accuracy/F1/recall/FPR budgets vs "
            "original NF4, faithful NF4-derived merged BF16 and native BF16; "
            "all outputs parser-valid"
        ),
        "selected_run_id": accepted[0]["run_id"] if accepted else None,
        "candidates": candidates,
    }
    write_quantization_json(root / "quantization-comparison.json", result)
    predictions = {
        n: [json.loads(s) for s in (root / n / "predictions.jsonl").read_text().splitlines()]
        for n in names
    }
    predictions["original_nf4_adapter"] = [
        json.loads(s) for s in (original / "predictions.jsonl").read_text().splitlines()
    ]
    write_quantization_json(
        root / "quantization-paired-comparisons.json", paired_validation_comparisons(predictions)
    )
    print(
        json.dumps(
            {
                "selected": result["selected_run_id"],
                "formats": [
                    {
                        "format": c["quantization"],
                        "passed": c["passed"],
                        "MiB": c["deployment_artifact_bytes"] / 2**20,
                        "accuracy": c["metrics"]["accuracy_all_rows"],
                        "f1": c["metrics"]["f1"],
                    }
                    for c in candidates
                ],
            },
            indent=2,
        )
    )
    return result


@app.local_entrypoint()
def main(
    phase: str = "baseline", collect_only: bool = False, resume_runtime_only: bool = False
) -> None:
    """Require merge parity, validate native BF16, then fan out the quantization sweep."""
    output = ROOT / "artifacts/evaluations/quantization"
    # Include both merge attempts, three HF baselines, native BF16, nine quants and calibration.
    listed_ceiling = (1800 * 3 + 5400 * (4 + len(FORMATS))) * (
        0.000222 + 2 * 0.0000131 + 16 * 0.00000222
    )
    if listed_ceiling > 23:
        raise ValueError("whole-path listed function timeout ceiling exceeds $23")
    gate = json.loads((output / "nf4-merge-baseline-comparison.json").read_text())
    if not gate["passed"]:
        raise ValueError("BF16 merge did not pass parity; quantization is blocked")
    if phase not in ("baseline", "sweep"):
        raise ValueError("phase must be baseline or sweep")
    launch_path = (
        ROOT
        / "artifacts/quantization"
        / ("gguf-launch.json" if phase == "baseline" else "gguf-sweep-launch.json")
    )
    launch = {
        "benchmark_id": BENCHMARK_ID,
        "llama_cpp_revision": CPP_REVISION,
        "script_sha256": artifact_sha256(Path(__file__)),
        "toolchain_script_sha256": artifact_sha256(ROOT / "scripts/modal_quantization_image.py"),
        "evaluation_helper_sha256": artifact_sha256(
            ROOT / "packages/evaluation/src/tinyseclm_eval/quantization.py"
        ),
        "formats": list(FORMATS),
        "server_settings": SERVER_SETTINGS,
        "request_settings": REQUEST_SETTINGS,
        "baseline_maximum_loss": 0.005,
        "quantization_maximum_loss": 0.02,
        "listed_function_timeout_ceiling_usd": listed_ceiling,
        "selection_policy": (
            "smallest artifact passing point-metric budgets vs all three references"
        ),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    if phase == "sweep":
        baseline_launch = ROOT / "artifacts/quantization/gguf-launch.json"
        frozen_baseline = json.loads(baseline_launch.read_text())
        for key in ("formats", "server_settings", "request_settings", "evaluation_helper_sha256"):
            if frozen_baseline[key] != launch[key]:
                raise ValueError("sweep inference protocol differs from the native baseline")
        launch["native_baseline_launch_sha256"] = artifact_sha256(baseline_launch)
    if launch_path.exists():
        previous = json.loads(launch_path.read_text())
        checked_keys = (
            "toolchain_script_sha256",
            "evaluation_helper_sha256",
            "formats",
            "server_settings",
            "request_settings",
        )
        if not resume_runtime_only:
            checked_keys = (*checked_keys, "script_sha256")
        if not collect_only and any(previous[k] != launch[k] for k in checked_keys):
            raise ValueError("native execution specification changed")
        if resume_runtime_only and not collect_only:
            write_quantization_json(
                ROOT / "artifacts/quantization" / f"runtime-resume-{launch['script_sha256']}.json",
                {
                    "original_launch_source_sha256": previous["script_sha256"],
                    "execution_source_sha256": launch["script_sha256"],
                    "reason": "async checkpoint I/O, disable HTTP keep-alive, capture fatal stderr",
                    "inference_protocol_unchanged": True,
                },
            )
        launch = previous
    else:
        write_quantization_json(launch_path, launch)
    if phase == "baseline":
        if not collect_only:
            calibration = ROOT / "artifacts/processed/meajor-quantization-calibration-v1"
            with calibration_volume.batch_upload(force=True) as upload:
                for filename in ("inputs.jsonl", "manifest.json"):
                    upload.put_file(calibration / filename, "/" + filename)
            preparation = prepare_gguf_and_importance_matrix.remote()
            write_quantization_json(
                ROOT / "artifacts/quantization/gguf-preparation.json", preparation
            )
            evaluate_gguf.remote("BF16", preparation, launch)
        collect(["gguf_BF16"])
        candidate = json.loads((output / "gguf_BF16/summary.json").read_text())
        original = (
            ROOT
            / "artifacts/evaluations/modal-validation5000"
            / BENCHMARK_ID
            / "attention_all28/summary.json"
        )
        checks = {
            "native_vs_merged": compression_quality_checks(
                json.loads((output / "nf4_dequant_merged_bf16/summary.json").read_text()),
                candidate,
                maximum_loss=0.005,
            ),
            "native_vs_original": compression_quality_checks(
                json.loads(original.read_text()), candidate, maximum_loss=0.005
            ),
        }
        write_quantization_json(
            output / "native-baseline-gate.json",
            {"passed": all(v["passed"] for v in checks.values()), "checks": checks},
        )
        print(json.dumps(checks, indent=2))
    else:
        native = json.loads((output / "native-baseline-gate.json").read_text())
        if not native["passed"]:
            raise ValueError("native BF16 baseline failed; low-bit quantization is blocked")
        if not collect_only:
            preparation = json.loads(
                (ROOT / "artifacts/quantization/gguf-preparation.json").read_text()
            )
            for result in evaluate_gguf.starmap(
                [(f, preparation, launch) for f in FORMATS],
                order_outputs=False,
                return_exceptions=True,
            ):
                if isinstance(result, BaseException):
                    print(f"Quantization failed: {type(result).__name__}: {result}")
                else:
                    print(f"Completed {result}")
        collect(["gguf_" + f for f in FORMATS])
        compare_and_select()
