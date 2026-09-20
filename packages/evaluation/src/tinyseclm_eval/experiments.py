"""Read completed evaluation artifacts for the local experiment inventory API."""

import json
from pathlib import Path

from tinyseclm_core.schemas import EvaluationExperimentMetrics, EvaluationExperimentSummary


def list_completed_evaluation_experiments(directory: Path) -> list[EvaluationExperimentSummary]:
    """Return valid completed run summaries without exposing prediction content."""
    if not directory.is_dir():
        return []
    experiments: list[EvaluationExperimentSummary] = []
    for run_directory in directory.iterdir():
        if not run_directory.is_dir():
            continue
        summary_path = run_directory / "summary.json"
        metadata_path = run_directory / "run-metadata.json"
        if not summary_path.is_file() or not metadata_path.is_file():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            experiments.append(
                EvaluationExperimentSummary(
                    run_id=str(metadata["run_id"]),
                    model_name=str(metadata["model"]),
                    backend=str(metadata["backend"]),
                    adapter_label=metadata.get("adapter_label"),
                    dataset=metadata.get("dataset"),
                    dataset_version=metadata.get("dataset_version"),
                    dataset_split=metadata.get("dataset_split"),
                    completed_at=summary.get("generated_at"),
                    metrics=EvaluationExperimentMetrics(
                        precision=summary["precision"],
                        recall=summary["recall"],
                        f1=summary["f1"],
                        false_positive_rate=summary["false_positive_rate"],
                        valid_structured_output_rate=summary["valid_structured_output_rate"],
                        average_latency_ms=summary.get("average_latency_ms"),
                        total_records=summary["total_records"],
                    ),
                )
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return sorted(experiments, key=lambda experiment: experiment.completed_at or "", reverse=True)
