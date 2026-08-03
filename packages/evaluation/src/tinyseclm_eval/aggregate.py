"""Compute reproducible classification summaries from prediction artifacts.

This module reads normalized per-example JSONL, calculates binary metrics with
scikit-learn, preserves run metadata, and emits focused false-positive,
false-negative, and malformed-output files for manual error analysis.
"""

import csv
import importlib.metadata
import json
import platform
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sklearn.metrics import (  # type: ignore[import-untyped]
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def read_predictions(path: Path) -> list[dict[str, Any]]:
    """Read JSONL prediction records."""
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: prediction must be an object")
            records.append(value)
    return records


def aggregate_predictions(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute binary classification and structured-output metrics."""
    parsed = [record for record in records if record.get("parse_valid") is True]
    y_true = [str(record["label"]) for record in parsed]
    y_pred = [str(record["prediction"]) for record in parsed]
    if parsed:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=["phishing"],
            average="binary",
            pos_label="phishing",
            zero_division=0,
        )
        matrix = confusion_matrix(y_true, y_pred, labels=["benign", "phishing"])
        tn, fp, fn, tp = (int(value) for value in matrix.ravel())
        accuracy = float(accuracy_score(y_true, y_pred))
    else:
        precision = recall = f1 = accuracy = 0.0
        tn = fp = fn = tp = 0
    benign_total = tn + fp
    phishing_total = tp + fn
    latencies = [
        float(record["latency_ms"]) for record in records if record.get("latency_ms") is not None
    ]
    metadata: dict[str, Any] = next(
        (record.get("run_metadata", {}) for record in records if record.get("run_metadata")), {}
    )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_records": len(records),
        "parsed_records": len(parsed),
        "malformed_records": len(records) - len(parsed),
        "valid_structured_output_rate": len(parsed) / len(records) if records else 0.0,
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_count": fp,
        "false_negative_count": fn,
        "false_positive_rate": fp / benign_total if benign_total else 0.0,
        "false_negative_rate": fn / phishing_total if phishing_total else 0.0,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "average_latency_ms": statistics.fmean(latencies) if latencies else None,
        "run_metadata": metadata,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("inspect-ai", "pydantic", "scikit-learn")
            },
        },
    }


def error_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select false positives, false negatives, and malformed outputs."""
    selected: list[dict[str, Any]] = []
    for record in records:
        if record.get("parse_valid") is not True:
            kind = "malformed"
        elif record.get("label") == "benign" and record.get("prediction") == "phishing":
            kind = "false_positive"
        elif record.get("label") == "phishing" and record.get("prediction") == "benign":
            kind = "false_negative"
        else:
            continue
        selected.append({"error_type": kind, **record})
    return selected


def write_error_artifacts(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Write error analysis as JSONL and a compact CSV companion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = error_records(records)
    with path.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    csv_path = path.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["error_type", "example_id", "label", "prediction", "raw_output"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(selected)
