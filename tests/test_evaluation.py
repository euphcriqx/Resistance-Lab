"""Metric calculations, per-load breakdown, and data-derived summaries."""
from __future__ import annotations

import numpy as np
import pytest

from backend.evaluation import (
    binary_metrics,
    build_analytical_summary,
    class_name,
    per_load_metrics,
    prediction_counts,
)


def test_binary_metrics_match_worked_example():
    metrics, confusion = binary_metrics([0, 0, 1, 1, 1], [0, 1, 1, 0, 1])
    assert confusion == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
    assert metrics["accuracy"] == pytest.approx(3 / 5)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["support"] == 5


def test_binary_metrics_zero_division_cases():
    perfect = binary_metrics([0, 1, 1], [0, 1, 1])
    assert perfect[1] == {"tn": 1, "fp": 0, "fn": 0, "tp": 2}
    assert perfect[0]["accuracy"] == 1.0
    assert perfect[0]["f1"] == 1.0

    no_positive_predictions = binary_metrics([0, 1, 0, 1], [0, 0, 0, 0])
    assert no_positive_predictions[0]["precision"] == 0.0
    assert no_positive_predictions[0]["recall"] == 0.0
    assert no_positive_predictions[0]["f1"] == 0.0
    assert no_positive_predictions[0]["accuracy"] == pytest.approx(0.5)
    assert no_positive_predictions[1] == {"tn": 2, "fp": 0, "fn": 2, "tp": 0}

    all_wrong = binary_metrics([0, 0, 1, 1], [1, 1, 0, 0])
    assert all_wrong[1] == {"tn": 0, "fp": 2, "fn": 2, "tp": 0}
    assert all_wrong[0]["accuracy"] == 0.0


def test_binary_metrics_shape_validation():
    with pytest.raises(ValueError, match="same shape"):
        binary_metrics([0, 1], [0])


def test_per_load_metrics_breakdown_and_totals():
    y_true = np.array([0, 1, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1, 1, 0, 0])
    loads = np.array([12, 6, 12, 6, 24, 24, 12])
    rows = per_load_metrics(y_true, y_pred, loads)
    assert [row["load_ohms"] for row in rows] == [6.0, 12.0, 24.0]
    assert sum(row["records"] for row in rows) == len(y_true)
    assert sum(row["correct"] for row in rows) == int(np.sum(y_true == y_pred))
    by_load = {row["load_ohms"]: row for row in rows}

    load_6 = by_load[6.0]
    assert load_6["records"] == 2
    assert load_6["actual_normal"] == 1 and load_6["actual_faulty"] == 1
    assert load_6["predicted_normal"] == 0 and load_6["predicted_faulty"] == 2
    assert load_6["confusion_matrix"] == {"tn": 0, "fp": 1, "fn": 0, "tp": 1}
    assert load_6["accuracy"] == pytest.approx(0.5)
    assert load_6["precision"] == pytest.approx(0.5)
    assert load_6["recall"] == pytest.approx(1.0)
    assert load_6["f1"] == pytest.approx(2 / 3)

    load_12 = by_load[12.0]
    assert load_12["confusion_matrix"] == {"tn": 1, "fp": 0, "fn": 2, "tp": 0}
    assert load_12["accuracy"] == pytest.approx(1 / 3)
    assert load_12["precision"] == 0.0
    assert load_12["recall"] == 0.0
    assert load_12["f1"] == 0.0

    load_24 = by_load[24.0]
    assert load_24["confusion_matrix"] == {"tn": 1, "fp": 0, "fn": 0, "tp": 1}
    assert load_24["accuracy"] == 1.0


def test_prediction_counts():
    counts = prediction_counts([0, 0, 1, 1, 1], [0, 1, 1, 0, 1])
    assert counts == {
        "total": 5,
        "correct": 3,
        "predicted_normal": 2,
        "predicted_faulty": 3,
        "actual_normal": 2,
        "actual_faulty": 3,
    }
    assert class_name(0) == "Normal"
    assert class_name(1) == "Faulty / Loose"


def test_analytical_summary_is_derived_from_actual_results():
    split_summary = {
        "train_records": 140,
        "test_records": 60,
        "test_class_distribution": {"Normal": 15, "Faulty / Loose": 45},
    }
    metrics = {"accuracy": 0.9, "precision": 0.92, "recall": 0.95, "f1": 0.935}
    confusion = {"tn": 12, "fp": 3, "fn": 2, "tp": 43}
    per_load = [
        {"load_ohms": 24.0, "accuracy": 1.0, "records": 12, "correct": 12},
        {"load_ohms": 9.0, "accuracy": 0.75, "records": 8, "correct": 6},
    ]
    summary = build_analytical_summary("Decision Tree", split_summary, metrics, confusion, per_load)
    assert "60 independent held-out records" in summary
    assert "15 Normal and 45 Faulty / Loose" in summary
    assert "Decision Tree" in summary
    assert "90.0% accuracy" in summary
    assert "92.0% precision" in summary
    assert "95.0% recall" in summary
    assert "93.5% F1" in summary
    assert "43 faulty and 12 normal" in summary
    assert "3 false-positive and 2 false-negative" in summary
    assert "ranged from 75.0% at 9 Ω to 100.0% at 24 Ω" in summary
    assert "fitted on 140 training records" in summary
    assert "simulated experiment only" in summary
    assert "not a validated field-deployment measure" in summary


def test_analytical_summary_single_load_branch():
    summary = build_analytical_summary(
        "Decision Tree",
        {
            "train_records": 10,
            "test_records": 5,
            "test_class_distribution": {"Normal": 1, "Faulty / Loose": 4},
        },
        {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
        {"tn": 1, "fp": 0, "fn": 0, "tp": 4},
        [{"load_ohms": 12.0, "accuracy": 1.0, "records": 5, "correct": 5}],
    )
    assert "With only one electrical load" in summary
    assert "12 Ω" in summary
    assert "5/5 records" in summary
    assert "across 1 load levels" not in summary
