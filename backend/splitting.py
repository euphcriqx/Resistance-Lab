"""Reproducible, group-aware train/test splitting."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .errors import ValidationAppError


class SplitError(ValidationAppError):
    pass


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    return {
        "Normal": int(np.sum(labels == 0)),
        "Faulty / Loose": int(np.sum(labels == 1)),
    }


@dataclass
class SplitResult:
    train_indices: np.ndarray
    test_indices: np.ndarray
    summary: dict[str, Any]


def grouped_stratified_split(
    labels: Sequence[int] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    test_percent: float,
    split_seed: int,
) -> SplitResult:
    """Split records so that no group appears in both training and testing.

    Uses Scikit-learn's StratifiedGroupKFold with a fixed seed. Candidate fold
    counts are evaluated deterministically and the valid split whose held-out
    share is closest to the requested share is selected. Both classes must be
    present in both partitions.
    """
    y = np.asarray(labels, dtype=np.int64)
    group_values = np.asarray([str(value) for value in groups], dtype=object)
    if y.ndim != 1 or group_values.ndim != 1 or len(y) != len(group_values):
        raise SplitError("Labels and groups must be one-dimensional and aligned.")
    if not isinstance(split_seed, (int, np.integer)) or isinstance(split_seed, bool) or split_seed < 0:
        raise SplitError("Split seed must be a nonnegative integer.")
    if not math.isfinite(float(test_percent)) or not 10 <= float(test_percent) <= 50:
        raise SplitError("Held-out test share must be between 10% and 50%.")
    if len(y) < 4:
        raise SplitError("At least four valid labeled records are required.")
    classes = set(np.unique(y).tolist())
    if classes != {0, 1}:
        raise SplitError("Training requires both Normal and Faulty / Loose examples.")

    unique_groups = list(dict.fromkeys(group_values.tolist()))
    if len(unique_groups) < 2:
        raise SplitError("At least two independent groups are required for a held-out split.")

    n_records = len(y)
    max_splits = min(len(unique_groups), 10)
    target_splits = max(2, min(max_splits, int(round(100.0 / float(test_percent)))))
    candidate_counts = sorted(
        range(2, max_splits + 1),
        key=lambda count: (abs(count - target_splits), count),
    )

    best: tuple[float, int, int, np.ndarray, np.ndarray] | None = None
    feature_placeholder = np.zeros((n_records, 1), dtype=np.float64)
    for n_splits in candidate_counts:
        try:
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=int(split_seed),
            )
            candidates = list(splitter.split(feature_placeholder, y, group_values))
        except ValueError:
            continue
        for fold_index, (train_idx, test_idx) in enumerate(candidates):
            if not len(train_idx) or not len(test_idx):
                continue
            train_classes = set(np.unique(y[train_idx]).tolist())
            test_classes = set(np.unique(y[test_idx]).tolist())
            if train_classes != {0, 1} or test_classes != {0, 1}:
                continue
            actual = len(test_idx) / n_records * 100.0
            score = abs(actual - float(test_percent)) + fold_index * 1e-9 + n_splits * 1e-12
            if best is None or score < best[0]:
                best = (score, n_splits, fold_index, np.sort(train_idx), np.sort(test_idx))

    if best is None:
        raise SplitError(
            "Cannot create a grouped, stratified held-out split with both classes in "
            "training and testing. Add independent groups/runs with Normal and Faulty / Loose "
            "records, or adjust the dataset."
        )

    _, n_splits, fold_index, train_indices, test_indices = best
    train_groups = set(group_values[train_indices].tolist())
    test_groups = set(group_values[test_indices].tolist())
    overlap = train_groups & test_groups
    if overlap:
        raise SplitError("Internal split validation failed: a group appears in both partitions.")

    actual_percent = len(test_indices) / n_records * 100.0
    summary = {
        "strategy": "StratifiedGroupKFold (Scikit-learn)",
        "random_seed": int(split_seed),
        "requested_test_percent": float(test_percent),
        "actual_test_percent": actual_percent,
        "total_records": int(n_records),
        "train_records": int(len(train_indices)),
        "test_records": int(len(test_indices)),
        "total_groups": len(unique_groups),
        "train_groups": len(train_groups),
        "test_groups": len(test_groups),
        "group_overlap_count": 0,
        "n_splits": int(n_splits),
        "selected_fold": int(fold_index),
        "class_distribution": _class_counts(y),
        "train_class_distribution": _class_counts(y[train_indices]),
        "test_class_distribution": _class_counts(y[test_indices]),
        "grouping": "Whole groups are assigned to either training or testing; no group is split.",
    }

    return SplitResult(train_indices=train_indices, test_indices=test_indices, summary=summary)
