"""Quality budgets and immutable prediction artifacts for compression experiments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tinyseclm_core.errors import ModelOutputError
from tinyseclm_core.parsing import parse_assessment


def artifact_sha256(path: Path) -> str:
    """Hash an artifact without loading model weights into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_quantization_json(path: Path, value: Any) -> None:
    """Atomically persist metadata without exposing its contents in logs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def verified_validation_inputs(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load only the frozen validation inputs, rejecting assistant targets and corruption."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["split"] != "validation" or manifest["protected_test_used"]:
        raise ValueError("compression evaluation requires protected-test-free validation")
    for filename, expected in manifest["files_sha256"].items():
        if artifact_sha256(directory / filename) != expected:
            raise ValueError(f"frozen benchmark checksum mismatch: {filename}")
    rows = [json.loads(line) for line in (directory / "inputs.jsonl").read_text().splitlines()]
    if len(rows) != manifest["total_records"] or len({r["example_id"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicate validation inputs")
    for row in rows:
        if "label" in row or [m["role"] for m in row["messages"]] != ["system", "user"]:
            raise ValueError("ground truth or an unexpected role is present in inference input")
    return manifest, rows


def resume_quantization_predictions(
    output: Path, expected_ids: set[str], specification: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Protect run identity and resume only complete, uniquely identified prediction batches."""
    output.mkdir(parents=True, exist_ok=True)
    spec_path = output / "run-spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != specification:
        raise ValueError("refusing to change a frozen compression run specification")
    write_quantization_json(spec_path, specification)
    completed: dict[str, dict[str, Any]] = {}
    for path in sorted((output / "batches").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["example_id"]
            if key not in expected_ids or key in completed:
                raise ValueError("unexpected or duplicate persisted prediction ID")
            completed[key] = row
    return completed


def parsed_quantization_prediction(example_id: str, raw_output: str) -> dict[str, Any]:
    """Apply the canonical security parser while keeping failures and recoveries visible."""
    try:
        parsed = parse_assessment(raw_output)
        prediction: str | None = parsed.assessment.label.value
        score: float | None = parsed.assessment.risk_score
        warnings = list(parsed.warnings)
    except ModelOutputError:
        prediction = None
        score = None
        warnings = []
    return {
        "example_id": example_id,
        "prediction": prediction,
        "risk_score": score,
        "parse_valid": prediction is not None,
        "raw_output": raw_output,
        "parsing_warnings": warnings,
    }


def persist_quantization_batch(output: Path, batch: Sequence[dict[str, Any]]) -> None:
    """Persist one batch atomically, with no assistant answer or ground truth in the inputs."""
    if not batch or len({r["example_id"] for r in batch}) != len(batch):
        raise ValueError("empty or duplicate prediction batch")
    directory = output / "batches"
    directory.mkdir(exist_ok=True)
    path = directory / f"{len(list(directory.glob('*.jsonl'))):06d}.jsonl"
    if path.exists():
        raise FileExistsError("refusing to overwrite prediction batch")
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in batch))
    temporary.replace(path)


def finalize_quantization_predictions(
    benchmark: Path, output: Path, completed: dict[str, dict[str, Any]]
) -> str:
    """Join ground truth after inference and return the finalized prediction checksum."""
    _, rows = verified_validation_inputs(benchmark)
    labels = {
        row["example_id"]: row["label"]
        for row in (json.loads(s) for s in (benchmark / "labels.jsonl").read_text().splitlines())
    }
    ids = {row["example_id"] for row in rows}
    if completed.keys() != ids or labels.keys() != ids:
        raise ValueError("incomplete predictions or mismatched ground-truth IDs")
    path = output / "predictions.jsonl"
    with path.open("w") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    {**completed[row["example_id"]], "label": labels[row["example_id"]]},
                    sort_keys=True,
                )
                + "\n"
            )
    return artifact_sha256(path)


def compression_quality_checks(
    reference: dict[str, Any], candidate: dict[str, Any], *, maximum_loss: float
) -> dict[str, Any]:
    """Apply declared absolute quality tolerances; invalid outputs cannot improve selection."""
    if not 0 <= maximum_loss < 1:
        raise ValueError("maximum loss must be a fraction in [0, 1)")
    if candidate["total_records"] != reference["total_records"] or not reference["total_records"]:
        raise ValueError("quality comparisons require the same non-empty benchmark")
    changes = {
        "accuracy_loss": reference["accuracy_all_rows"] - candidate["accuracy_all_rows"],
        "f1_loss": reference["f1"] - candidate["f1"],
        "recall_loss": reference["recall"] - candidate["recall"],
        "false_positive_rate_increase": candidate["false_positive_rate"]
        - reference["false_positive_rate"],
    }
    checks = {key: value <= maximum_loss + 1e-12 for key, value in changes.items()}
    checks["all_outputs_parser_valid"] = candidate["valid_structured_output_rate"] == 1.0
    return {
        "passed": all(checks.values()),
        "maximum_loss": maximum_loss,
        "changes": changes,
        "checks": checks,
    }
