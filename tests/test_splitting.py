"""Group-aware stratified split correctness and reproducibility."""
from __future__ import annotations

import numpy as np
import pytest

from backend.errors import ValidationAppError
from backend.splitting import SplitError, grouped_stratified_split


def make_grouped_data(seed_count: int = 10):
    labels = []
    groups = []
    for seed in range(seed_count):
        for severity_index in range(4):
            for load in (6, 9, 12, 18, 24):
                labels.append(0 if severity_index == 0 else 1)
                groups.append(f"seed:{seed}")
    return np.asarray(labels), np.asarray(groups, dtype=object)


def test_split_is_reproducible_and_leak_free():
    labels, groups = make_grouped_data()
    first = grouped_stratified_split(labels, groups, 25.0, 42)
    second = grouped_stratified_split(labels, groups, 25.0, 42)
    np.testing.assert_array_equal(first.train_indices, second.train_indices)
    np.testing.assert_array_equal(first.test_indices, second.test_indices)
    assert first.summary == second.summary

    train = set(first.train_indices.tolist())
    test = set(first.test_indices.tolist())
    assert train.isdisjoint(test)
    assert train | test == set(range(len(labels)))
    assert len(first.train_indices) + len(first.test_indices) == len(labels)
    assert set(labels[first.train_indices].tolist()) == {0, 1}
    assert set(labels[first.test_indices].tolist()) == {0, 1}
    assert set(groups[first.train_indices].tolist()).isdisjoint(
        set(groups[first.test_indices].tolist())
    )

    summary = first.summary
    assert summary["random_seed"] == 42
    assert summary["requested_test_percent"] == 25.0
    assert summary["total_records"] == len(labels)
    assert summary["train_records"] == len(first.train_indices)
    assert summary["test_records"] == len(first.test_indices)
    assert summary["actual_test_percent"] == pytest.approx(
        len(first.test_indices) / len(labels) * 100.0
    )
    assert summary["total_groups"] == 10
    assert summary["train_groups"] + summary["test_groups"] == 10
    assert summary["group_overlap_count"] == 0
    assert summary["strategy"].startswith("StratifiedGroupKFold")
    assert summary["class_distribution"] == {"Normal": 50, "Faulty / Loose": 150}
    assert summary["train_class_distribution"]["Normal"] == int(np.sum(labels[first.train_indices] == 0))
    assert summary["test_class_distribution"]["Faulty / Loose"] == int(np.sum(labels[first.test_indices] == 1))
    assert 2 <= summary["n_splits"] <= 10
    assert 0 <= summary["selected_fold"] < summary["n_splits"]


def test_different_seeds_change_assignment():
    labels, groups = make_grouped_data()
    outcomes = {
        tuple(grouped_stratified_split(labels, groups, 25.0, seed).test_indices.tolist())
        for seed in range(6)
    }
    assert len(outcomes) > 1


def test_group_whole_assignment_with_imbalanced_group_sizes():
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f", "g", "g"])
    split = grouped_stratified_split(labels, groups, 30.0, 7)
    train_groups = set(groups[split.train_indices].tolist())
    test_groups = set(groups[split.test_indices].tolist())
    assert train_groups.isdisjoint(test_groups)
    assert train_groups | test_groups == set(groups.tolist())
    for group in groups:
        members = set(np.flatnonzero(groups == group).tolist())
        assert members <= set(split.train_indices.tolist()) or members <= set(
            split.test_indices.tolist()
        )


def test_split_rejects_invalid_requests():
    labels, groups = make_grouped_data()
    for percent in (9.9, 50.1, float("nan")):
        with pytest.raises(SplitError, match="between 10% and 50%"):
            grouped_stratified_split(labels, groups, percent, 42)
    for seed in (-1, 1.5, True):
        with pytest.raises(SplitError, match="nonnegative integer"):
            grouped_stratified_split(labels, groups, 25.0, seed)  # type: ignore[arg-type]
    with pytest.raises(SplitError, match="At least four"):
        grouped_stratified_split([0, 1, 0], ["a", "b", "c"], 25.0, 42)
    with pytest.raises(SplitError, match="both Normal and Faulty"):
        grouped_stratified_split([1, 1, 1, 1], ["a", "b", "c", "d"], 25.0, 42)
    with pytest.raises(SplitError, match="At least two independent groups"):
        grouped_stratified_split([0, 1, 0, 1], ["same"] * 4, 25.0, 42)
    with pytest.raises(SplitError, match="one-dimensional"):
        grouped_stratified_split([0, 1, 0, 1], ["a", "b"], 25.0, 42)


def test_missing_class_in_one_partition_is_rejected():
    # Two groups, each pure: any whole-group split cannot leave both classes on both sides.
    labels = np.array([0, 0, 0, 1, 1, 1])
    groups = np.array(["normal", "normal", "normal", "faulty", "faulty", "faulty"])
    with pytest.raises(SplitError, match="Cannot create a grouped"):
        grouped_stratified_split(labels, groups, 33.0, 3)
    assert issubclass(SplitError, ValidationAppError)
