"""Collect finished quantization runs without waiting for or restarting other workers."""

from __future__ import annotations

import json
from pathlib import Path

from modal_gguf_quantization import BENCHMARK_ID, FORMATS, collect, result_volume
from modal_quantization_boundary import BOUNDARY_FORMATS

from tinyseclm_eval.quantization import compression_quality_checks, write_quantization_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Publish provisional quality checks; final selection requires the complete sweep."""
    root = ROOT / "artifacts/evaluations/quantization"
    original = (
        ROOT
        / "artifacts/evaluations/modal-validation5000"
        / BENCHMARK_ID
        / "attention_all28/summary.json"
    )
    references = {
        "original_nf4_adapter": json.loads(original.read_text()),
        **{
            name: json.loads((root / name / "summary.json").read_text())
            for name in ("nf4_dequant_merged_bf16", "gguf_BF16")
        },
    }
    candidates = []
    for format_name in (*FORMATS, *BOUNDARY_FORMATS):
        name = "gguf_" + format_name
        files = result_volume.listdir(name)
        if not any(Path(f.path).name == "run-metadata.json" for f in files):
            continue
        if not (root / name / "summary.json").exists():
            collect([name])
        metrics = json.loads((root / name / "summary.json").read_text())
        metadata = json.loads((root / name / "run-metadata.json").read_text())
        gates = {
            ref: compression_quality_checks(summary, metrics, maximum_loss=0.02)
            for ref, summary in references.items()
        }
        candidates.append(
            {
                "run_id": name,
                "quantization": format_name,
                "deployment_artifact_bytes": metadata["deployment_artifact_bytes"],
                "artifact_sha256": metadata["artifact_sha256"],
                "passed": all(g["passed"] for g in gates.values()),
                "checks": gates,
                "metrics": metrics,
            }
        )
    write_quantization_json(
        root / "quantization-progress.json",
        {
            "benchmark_id": BENCHMARK_ID,
            "complete": False,
            "selected_run_id": None,
            "candidates": candidates,
            "purpose": "provisional progress only; final selection requires all twelve candidates",
        },
    )
    for candidate in candidates:
        print(
            candidate["run_id"],
            candidate["passed"],
            f"accuracy={candidate['metrics']['accuracy_all_rows']:.2%}",
            f"F1={candidate['metrics']['f1']:.4f}",
        )


if __name__ == "__main__":
    main()
