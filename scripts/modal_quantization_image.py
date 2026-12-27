"""Build and inspect the pinned CUDA llama.cpp toolchain used by quantization jobs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
CPP_REVISION = "31288c9c66e59377f7788d920678a565bb89dd37"
CPP_ROOT = "/opt/llama.cpp"
CUDA_IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu22.04"


def compile_llama_tools() -> None:
    """Compile with explicit build resources instead of the default image builder limits."""
    subprocess.run(
        [
            "cmake",
            "--build",
            f"{CPP_ROOT}/build",
            "--target",
            "llama-server",
            "llama-quantize",
            "llama-imatrix",
            "-j",
            "8",
        ],
        check=True,
    )


image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.11")
    .apt_install("git", "cmake", "build-essential", "libcurl4-openssl-dev")
    .run_commands(
        f"git clone https://github.com/ggml-org/llama.cpp.git {CPP_ROOT}",
        f"git -C {CPP_ROOT} checkout {CPP_REVISION}",
        "ln -s libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1",
        f"cmake -S {CPP_ROOT} -B {CPP_ROOT}/build "
        "-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=89 "
        "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs "
        "-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CCACHE=OFF",
    )
    .run_function(compile_llama_tools, cpu=8, memory=16384, timeout=3600)
    .uv_pip_install(
        "torch==2.8.0",
        "transformers==4.57.6",
        "pydantic==2.12.5",
        "httpx==0.28.1",
        "numpy==2.2.6",
        "sentencepiece",
        "protobuf",
        "pyyaml",
        "tqdm",
    )
    .run_commands(f"python -m pip install --no-deps {CPP_ROOT}/gguf-py")
    .env(
        {
            "PYTHONPATH": "/root",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(ROOT / "packages/core/src/tinyseclm_core", "/root/tinyseclm_core")
    .add_local_dir(ROOT / "packages/evaluation/src/tinyseclm_eval", "/root/tinyseclm_eval")
    .add_local_dir(ROOT / "packages/training/src/tinyseclm_training", "/root/tinyseclm_training")
    .add_local_file(Path(__file__), "/root/modal_quantization_image.py")
)
app = modal.App("tinyseclm-quantization-toolchain")


@app.function(image=image, gpu="L4", cpu=2, memory=4096, timeout=300, retries=0)
def inspect_toolchain() -> dict[str, Any]:
    """Record exact installed versions and CLI options without opening model or data files."""
    import importlib.metadata

    result: dict[str, Any] = {"llama_cpp_revision": CPP_REVISION, "cuda_image": CUDA_IMAGE}
    for tool in ("llama-server", "llama-quantize", "llama-imatrix"):
        process = subprocess.run(
            [f"{CPP_ROOT}/build/bin/{tool}", "--help"], capture_output=True, text=True, check=False
        )
        result[tool] = {"returncode": process.returncode, "help": process.stdout + process.stderr}
    result["packages"] = {
        n: importlib.metadata.version(n)
        for n in (
            "torch",
            "transformers",
            "tokenizers",
            "pydantic",
            "httpx",
            "numpy",
            "sentencepiece",
            "protobuf",
            "gguf",
        )
    }
    result["pip_freeze"] = subprocess.check_output(["python", "-m", "pip", "freeze"], text=True)
    return result


@app.local_entrypoint()
def main() -> None:
    """Save the toolchain probe under ignored artifacts for CLI verification and provenance."""
    result = inspect_toolchain.remote()
    path = ROOT / "artifacts/quantization/toolchain-probe.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "llama_cpp_revision": CPP_REVISION,
                "packages": result["packages"],
                "help_returncodes": {
                    n: result[n]["returncode"]
                    for n in ("llama-server", "llama-quantize", "llama-imatrix")
                },
            },
            indent=2,
        )
    )
