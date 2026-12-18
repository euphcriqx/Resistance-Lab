"""Held-out evaluation metrics and data-driven analytical summary."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from .config import CLASS_LABELS


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def binary_metrics(y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray) -> tuple[dict[str, Any], dict[str, int]]:
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if true.shape != pred.shape:
        raise ValueError("Truth and prediction arrays must have the same shape.")
    matrix = confusion_matrix(true, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    metrics = {
        "accuracy": float(accuracy_score(true, pred)) if len(true) else 0.0,
        "precision": float(precision_score(true, pred, pos_label=1, zero_division=0)) if len(true) else 0.0,
        "recall": float(recall_score(true, pred, pos_label=1, zero_division=0)) if len(true) else 0.0,
        "f1": float(f1_score(true, pred, pos_label=1, zero_division=0)) if len(true) else 0.0,
        "support": int(len(true)),
    }
    confusion = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    # Cross-check sklearn's metric outputs against explicit confusion counts.
    if len(true):
        assert abs(metrics["accuracy"] - (tp + tn) / len(true)) < 1e-15
    return metrics, confusion


def per_load_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    loads: Sequence[float] | np.ndarray,
) -> list[dict[str, Any]]:
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    load_values = np.asarray(loads, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for load in sorted(np.unique(load_values).tolist()):
        mask = load_values == load
        subset_true = true[mask]
        subset_pred = pred[mask]
        metrics, confusion = binary_metrics(subset_true, subset_pred)
        correct = int(np.sum(subset_true == subset_pred))
        rows.append(
            {
                "load_ohms": float(load),
                "records": int(len(subset_true)),
                "correct": correct,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "actual_normal": int(np.sum(subset_true == 0)),
                "actual_faulty": int(np.sum(subset_true == 1)),
                "predicted_normal": int(np.sum(subset_pred == 0)),
                "predicted_faulty": int(np.sum(subset_pred == 1)),
                "confusion_matrix": confusion,
            }
        )
    return rows


def build_analytical_summary(
    classifier_display_name: str,
    split_summary: dict[str, Any],
    metrics: dict[str, Any],
    confusion: dict[str, int],
    per_load: list[dict[str, Any]],
) -> str:
    test_counts = split_summary["test_class_distribution"]
    test_total = int(split_summary["test_records"])
    train_total = int(split_summary["train_records"])
    normal_count = int(test_counts["Normal"])
    faulty_count = int(test_counts["Faulty / Loose"])
    sentences = [
        (
            f"On {test_total} independent held-out records ({normal_count} Normal and "
            f"{faulty_count} Faulty / Loose), the {classifier_display_name} achieved "
            f"{metrics['accuracy']:.1%} accuracy with {metrics['precision']:.1%} precision, "
            f"{metrics['recall']:.1%} recall, and {metrics['f1']:.1%} F1 for the Faulty / Loose class."
        )
    ]
    sentences.append(
        f"It correctly classified {confusion['tp']} faulty and {confusion['tn']} normal connections, "
        f"with {confusion['fp']} false-positive and {confusion['fn']} false-negative classifications."
    )
    if per_load:
        ordered = sorted(per_load, key=lambda row: (row["accuracy"], row["load_ohms"]))
        weakest = ordered[0]
        strongest = ordered[-1]
        if len(per_load) == 1:
            sentences.append(
                f"With only one electrical load in the held-out set, accuracy at "
                f"{strongest['load_ohms']:g} Ω was {strongest['accuracy']:.1%} ({strongest['correct']}/{strongest['records']} records)."
            )
        else:
            sentences.append(
                f"Accuracy by electrical load ranged from {weakest['accuracy']:.1%} at "
                f"{weakest['load_ohms']:g} Ω to {strongest['accuracy']:.1%} at "
                f"{strongest['load_ohms']:g} Ω across {len(per_load)} load levels."
            )
    sentences.append(
        f"The model was fitted on {train_total} training records from disjoint groups; "
        "these results describe this simulated experiment only and are not a validated field-deployment measure."
    )
    return " ".join(sentences)


def prediction_counts(y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray) -> dict[str, int]:
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    return {
        "total": int(len(true)),
        "correct": int(np.sum(true == pred)),
        "predicted_normal": int(np.sum(pred == 0)),
        "predicted_faulty": int(np.sum(pred == 1)),
        "actual_normal": int(np.sum(true == 0)),
        "actual_faulty": int(np.sum(true == 1)),
    }


def class_name(label: int) -> str:
    return CLASS_LABELS.get(int(label), str(label))
