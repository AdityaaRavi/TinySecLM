"""Bracket the observed Q6/Q5 quality boundary without changing the quality budget."""

from __future__ import annotations

import json
from pathlib import Path

from modal_gguf_quantization import (
    FORMATS,
    REQUEST_SETTINGS,
    SERVER_SETTINGS,
    app,
    collect,
    compare_and_select,
    evaluate_gguf,
)

from tinyseclm_eval.quantization import artifact_sha256, write_quantization_json

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_FORMATS = ("Q5_0", "Q5_1", "IQ4_NL")


@app.local_entrypoint()
def boundary(collect_only: bool = False, compare_complete: bool = False) -> None:
    """Evaluate three alternatives, then explicitly combine only complete full-cohort runs."""
    root = ROOT / "artifacts/evaluations/quantization"
    if compare_complete:
        # Preserve the initial sweep's completed comparisons before adding candidates.
        for filename in ("quantization-comparison.json", "quantization-paired-comparisons.json"):
            archive = root / ("initial-nine-" + filename)
            if not archive.exists():
                archive.write_bytes((root / filename).read_bytes())
        compare_and_select(formats=(*FORMATS, *BOUNDARY_FORMATS))
        return
    baseline = json.loads((root / "native-baseline-gate.json").read_text())
    if not baseline["passed"]:
        raise ValueError("native BF16 parity gate did not pass")
    parent = ROOT / "artifacts/quantization/gguf-sweep-launch.json"
    frozen = json.loads(parent.read_text())
    if (
        frozen["server_settings"] != SERVER_SETTINGS
        or frozen["request_settings"] != REQUEST_SETTINGS
    ):
        raise ValueError("boundary checks must retain the initial inference protocol")
    path = ROOT / "artifacts/quantization/gguf-boundary-launch.json"
    launch = {
        **frozen,
        "formats": list(BOUNDARY_FORMATS),
        "script_sha256": artifact_sha256(Path(__file__)),
        "evaluator_source_sha256": artifact_sha256(ROOT / "scripts/modal_gguf_quantization.py"),
        "parent_sweep_launch_sha256": artifact_sha256(parent),
        "rationale": (
            "Q6_K passes; Q5_K_M exceeds the false-positive budget. Compare legacy "
            "32-weight blocks, a biased 5-bit variant and nonlinear 4-bit packing."
        ),
        "listed_additional_function_timeout_ceiling_usd": 3
        * 5400
        * (0.000222 + 2 * 0.0000131 + 16 * 0.00000222),
    }
    if path.exists():
        if not collect_only and json.loads(path.read_text()) != launch:
            raise ValueError("refusing to change the frozen boundary experiment")
        launch = json.loads(path.read_text())
    else:
        write_quantization_json(path, launch)
    if not collect_only:
        preparation = json.loads(
            (ROOT / "artifacts/quantization/gguf-preparation.json").read_text()
        )
        for result in evaluate_gguf.starmap(
            [(f, preparation, launch) for f in BOUNDARY_FORMATS],
            order_outputs=False,
            return_exceptions=True,
        ):
            print(result)
    collect(["gguf_" + f for f in BOUNDARY_FORMATS])
