"""Uncertainty and paired comparisons for frozen security predictions."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
from scipy.stats import binomtest  # type: ignore[import-untyped]

from tinyseclm_eval.aggregate import aggregate_predictions


def wilson_interval(successes: int, total: int) -> list[float] | None:
    """Return a two-sided 95% Wilson interval, or None for an empty denominator."""
    if successes < 0 or successes > total or total < 0:
        raise ValueError("invalid binomial counts")
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def summarize_validation_predictions(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Extend legacy parsed metrics with all-row accuracy, validity and rate intervals."""
    summary = aggregate_predictions(records)
    matrix = summary["confusion_matrix"]
    total = len(records)
    correct = matrix["tn"] + matrix["tp"]
    scores = [
        (float(row["risk_score"]) - int(row["label"] == "phishing")) ** 2
        for row in records
        if row.get("parse_valid") is True and row.get("risk_score") is not None
    ]
    recovered = sum(
        row.get("parse_valid") is True and bool(row.get("parsing_warnings")) for row in records
    )
    summary.update(
        accuracy_all_rows=correct / total if total else 0.0,
        brier_score=sum(scores) / len(scores) if scores else None,
        accuracy_all_rows_ci95=wilson_interval(correct, total),
        recall_ci95=wilson_interval(matrix["tp"], matrix["tp"] + matrix["fn"]),
        false_positive_rate_ci95=wilson_interval(matrix["fp"], matrix["tn"] + matrix["fp"]),
        validity_ci95=wilson_interval(summary["parsed_records"], total),
        parser_recovered_records=recovered,
        unrecovered_structured_output_rate=(summary["parsed_records"] - recovered) / total
        if total
        else 0.0,
        parser_warning_counts=dict(
            Counter(warning for row in records for warning in row.get("parsing_warnings", []))
        ),
    )
    return summary


def _paired_prediction_table(
    left: Sequence[dict[str, Any]], right: Sequence[dict[str, Any]]
) -> Any:
    indices = {"benign": 0, "phishing": 1}
    left_by_id = {row["example_id"]: row for row in left}
    right_by_id = {row["example_id"]: row for row in right}
    if len(left_by_id) != len(left) or len(right_by_id) != len(right):
        raise ValueError("duplicate prediction IDs")
    if left_by_id.keys() != right_by_id.keys() or not left_by_id:
        raise ValueError("paired comparisons require identical, non-empty example IDs")
    table = np.zeros((2, 3, 3), dtype=np.int64)
    for example_id, a in left_by_id.items():
        b = right_by_id[example_id]
        if a["label"] != b["label"] or a["label"] not in indices:
            raise ValueError("inconsistent or unknown ground-truth labels")
        truth = indices[a["label"]]
        pa = indices.get(str(a.get("prediction")), 2) if a.get("parse_valid") is True else 2
        pb = indices.get(str(b.get("prediction")), 2) if b.get("parse_valid") is True else 2
        table[truth, pa, pb] += 1
    return table


def paired_validation_comparisons(
    runs: dict[str, list[dict[str, Any]]], *, resamples: int = 10000, seed: int = 42
) -> list[dict[str, Any]]:
    """Compare all pairs using class-stratified paired bootstrap and exact McNemar.

    Differences are right minus left. Bootstrap draws joint outcome counts,
    preserving pairing and the benchmark's fixed class balance. Holm correction
    covers the full pairwise family. Intervals condition on the saved checkpoints.
    """
    if resamples < 100:
        raise ValueError("at least 100 bootstrap resamples are required")
    rng = np.random.default_rng(seed)
    output: list[dict[str, Any]] = []
    for left_name, right_name in combinations(sorted(runs), 2):
        table = _paired_prediction_table(runs[left_name], runs[right_name])
        draws = np.zeros((resamples, 2, 3, 3), dtype=np.int64)
        for truth in range(2):
            count = int(table[truth].sum())
            if count:
                draws[:, truth] = rng.multinomial(
                    count, table[truth].ravel() / count, size=resamples
                ).reshape(resamples, 3, 3)
        left_draws = draws.sum(axis=3)
        right_draws = draws.sum(axis=2)

        def metrics(counts: Any) -> tuple[Any, Any]:
            correct = counts[:, 0, 0] + counts[:, 1, 1]
            accuracy = correct / counts.sum(axis=(1, 2))
            tp, fp, fn = counts[:, 1, 1], counts[:, 0, 1], counts[:, 1, 0]
            denominator = 2 * tp + fp + fn
            f1 = np.divide(
                2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0
            )
            return accuracy, f1

        left_accuracy, left_f1 = metrics(left_draws)
        right_accuracy, right_f1 = metrics(right_draws)
        left_only = right_only = 0
        for truth in range(2):
            left_only += int(table[truth, truth, :].sum() - table[truth, truth, truth])
            right_only += int(table[truth, :, truth].sum() - table[truth, truth, truth])
        discordant = left_only + right_only
        a = summarize_validation_predictions(runs[left_name])
        b = summarize_validation_predictions(runs[right_name])
        output.append(
            {
                "left": left_name,
                "right": right_name,
                "difference_direction": "right_minus_left",
                "accuracy_difference": b["accuracy_all_rows"] - a["accuracy_all_rows"],
                "accuracy_difference_ci95": np.quantile(
                    right_accuracy - left_accuracy, [0.025, 0.975]
                ).tolist(),
                "f1_difference": b["f1"] - a["f1"],
                "f1_difference_ci95": np.quantile(right_f1 - left_f1, [0.025, 0.975]).tolist(),
                "left_only_correct": left_only,
                "right_only_correct": right_only,
                "mcnemar_exact_p": float(
                    binomtest(min(left_only, right_only), discordant, 0.5).pvalue
                )
                if discordant
                else 1.0,
                "bootstrap_resamples": resamples,
                "bootstrap_seed": seed,
            }
        )
    maximum = 0.0
    for rank, row in enumerate(sorted(output, key=lambda item: item["mcnemar_exact_p"])):
        maximum = max(maximum, min(1.0, (len(output) - rank) * row["mcnemar_exact_p"]))
        row["mcnemar_holm_p"] = maximum
    return output
