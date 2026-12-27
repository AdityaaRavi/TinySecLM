"""Download and verify the selected GGUF with its prompt and research provenance."""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

from tinyseclm_eval.quantization import artifact_sha256, write_quantization_json

ROOT = Path(__file__).resolve().parents[1]
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
LICENSE_URL = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/{BASE_REVISION}/LICENSE"


def main() -> None:
    """Package only a complete passing selection; never download prediction content."""
    import modal

    results = ROOT / "artifacts/evaluations/quantization"
    comparison = json.loads((results / "quantization-comparison.json").read_text())
    if not comparison["complete"] or not comparison["selected_run_id"]:
        raise ValueError("no complete passing quantization selection exists")
    selected = next(
        row for row in comparison["candidates"] if row["run_id"] == comparison["selected_run_id"]
    )
    if not selected["passed"] or not all(g["passed"] for g in selected["checks"].values()):
        raise ValueError("selected model did not pass every declared quality gate")
    metadata = json.loads((results / selected["run_id"] / "run-metadata.json").read_text())
    if metadata["artifact_sha256"] != selected["artifact_sha256"]:
        raise ValueError("selection and model metadata disagree")
    name = f"qwen2_5_1_5b_attention_all28_nf4_merged_{selected['quantization']}_v1"
    output = ROOT / "artifacts/models" / name
    output.mkdir(parents=True, exist_ok=True)
    path = output / Path(selected["artifact_remote_path"]).name
    manifest_path = output / "artifact-manifest.json"
    if manifest_path.exists():
        frozen = json.loads(manifest_path.read_text())
        if (
            frozen["run_id"] != selected["run_id"]
            or frozen["files_sha256"][path.name] != selected["artifact_sha256"]
        ):
            raise ValueError("refusing to replace a frozen model package")
        for filename, digest in frozen["files_sha256"].items():
            if artifact_sha256(output / filename) != digest:
                raise ValueError(f"frozen model package checksum mismatch: {filename}")
        print(f"Reusing verified selected model: {path}")
        return
    if not path.exists() or artifact_sha256(path) != selected["artifact_sha256"]:
        volume = modal.Volume.from_name("tinyseclm-quantization-models")
        temporary = path.with_suffix(".gguf.partial")
        with temporary.open("wb") as handle:
            for chunk in volume.read_file(selected["artifact_remote_path"]):
                handle.write(chunk)
        if (
            artifact_sha256(temporary) != selected["artifact_sha256"]
            or temporary.stat().st_size != selected["deployment_artifact_bytes"]
        ):
            raise ValueError("selected GGUF download failed checksum or size verification")
        temporary.replace(path)
    specification = json.loads((results / selected["run_id"] / "run-spec.json").read_text())
    prompt = ROOT / "configs/prompts/phishing_binary_v1.txt"
    expected_prompt = specification["preparation"]["calibration"]["prompt_sha256"]
    if artifact_sha256(prompt) != expected_prompt:
        raise ValueError("current security prompt differs from the evaluated prompt")
    shutil.copyfile(prompt, output / "phishing_binary_v1.txt")
    license_path = output / "LICENSE.base-model"
    if not license_path.exists():
        with urllib.request.urlopen(LICENSE_URL, timeout=60) as response:
            license_path.write_bytes(response.read())
    write_quantization_json(output / "selection.json", selected)
    write_quantization_json(output / "run-metadata.json", metadata)
    write_quantization_json(output / "run-spec.json", specification)
    artifact_manifest = {
        "benchmark_id": comparison["benchmark_id"],
        "run_id": selected["run_id"],
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "base_model_revision": BASE_REVISION,
        "base_license_url": LICENSE_URL,
        "source": "NF4 training base dequantized to BF16, LoRA merged, then quantized",
        "protected_test_used": False,
        "files_sha256": {
            p.name: artifact_sha256(p)
            for p in (
                path,
                output / "phishing_binary_v1.txt",
                license_path,
                output / "selection.json",
                output / "run-metadata.json",
                output / "run-spec.json",
            )
        },
    }
    metrics = selected["metrics"]
    (output / "README.md").write_text(
        f"# TinySecLM attention-all28 / {selected['quantization']}\n\n"
        f"Standalone model: `{path.name}`. No separate adapter is required.\n\n"
        f"On the frozen balanced 5,000-row model-selection validation set: "
        f"accuracy {metrics['accuracy_all_rows']:.2%}, phishing F1 {metrics['f1']:.4f}, "
        f"recall {metrics['recall']:.2%}, FPR {metrics['false_positive_rate']:.2%}, "
        f"parser-valid output {metrics['valid_structured_output_rate']:.2%}.\n\n"
        "Use the included `phishing_binary_v1.txt` as the system message with the "
        "Qwen chat template, greedy decoding and a 128-token output cap. "
        "Evaluation used llama.cpp CUDA on an L4 at concurrency 16; "
        "these are not phone latency measurements.\n\n"
        "The export retains the NF4 approximation used during QLoRA training. "
        "Every format was quantized independently from its dense BF16 merge. "
        "The selection is the smallest tested artifact passing the declared "
        "two-percentage-point accuracy/F1/recall/FPR budgets and 100% validity.\n\n"
        "No final protected test has been run. Results cover one email source, "
        "one training seed and a context-filtered cohort at 50% phishing prevalence. "
        "Near-duplicate dependence and pretraining overlap remain unknown. "
        "Risk scores are not demonstrated calibrated probabilities.\n\n"
        f"Base: Qwen/Qwen2.5-1.5B-Instruct at `{BASE_REVISION}` (Apache-2.0); "
        "its license is included. Training source: MeAJOR v2.0, recorded as "
        "CC-BY-4.0 in the dataset manifest. This artifact is a TinySecLM "
        "fine-tuned and quantized derivative, not an official Qwen release. "
        "Keep dataset attribution and license notes with research derivatives.\n\n"
        "Full hashes, source identities, calibration, runtime, commands, "
        "quality gates and metrics are in the adjacent JSON files. "
        "Model weights and private evaluation records remain outside Git.\n"
    )
    artifact_manifest["files_sha256"]["README.md"] = artifact_sha256(output / "README.md")
    write_quantization_json(manifest_path, artifact_manifest)
    print(f"Verified selected model: {path}")


if __name__ == "__main__":
    main()
