"""Electrical feature equations, validation, and ground-truth exclusion."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from backend.config import FEATURE_LABELS, FEATURE_NAMES
from backend.features import (
    compute_electrical_features,
    derive_analysis_row,
    extract_features,
    feature_metadata,
    validate_electrical_inputs,
    validate_reference_resistance,
)


def test_feature_equations_are_exact_in_float64():
    features = compute_electrical_features(1.2, 0.8, 12.0, 0.05)
    assert list(features.keys()) == list(FEATURE_NAMES)
    assert features["contact_voltage_v"] == 1.2
    assert features["current_a"] == 0.8
    assert features["estimated_contact_resistance_ohm"] == pytest.approx(1.5, rel=0, abs=1e-15)
    assert features["load_ohms"] == 12.0
    assert features["load_normalized_resistance"] == pytest.approx(0.125, rel=0, abs=1e-15)
    assert features["resistance_ratio"] == pytest.approx(30.0, rel=0, abs=1e-14)
    assert features["contact_power_w"] == pytest.approx(0.96, rel=0, abs=1e-15)
    assert all(type(value) is float for value in features.values())


def test_metadata_matches_config():
    metadata = feature_metadata()
    assert [entry["name"] for entry in metadata] == list(FEATURE_NAMES)
    assert [entry["label"] for entry in metadata] == list(FEATURE_LABELS)


@pytest.mark.parametrize(
    ("voltage", "current", "load", "reference", "message"),
    [
        (-0.1, 1.0, 12.0, 0.05, "Contact voltage drop must be nonnegative."),
        (1.0, 0.0, 12.0, 0.05, "Current must be greater than zero."),
        (1.0, -1.0, 12.0, 0.05, "Current must be greater than zero."),
        (1.0, 1.0, 0.0, 0.05, "Load resistance must be greater than zero."),
        (1.0, 1.0, -5.0, 0.05, "Load resistance must be greater than zero."),
        (1.0, 1.0, 12.0, 0.0, "Reference resistance must be greater than zero."),
        (1.0, 1.0, 12.0, -0.05, "Reference resistance must be greater than zero."),
        (float("nan"), 1.0, 12.0, 0.05, "Contact voltage drop must be a finite number."),
        (1.0, float("inf"), 12.0, 0.05, "Current must be a finite number."),
        (1.0, 1.0, None, 0.05, "Load resistance must be a finite number."),
        (True, 1.0, 12.0, 0.05, "Contact voltage drop must be a finite number."),
        ("not-a-number", 1.0, 12.0, 0.05, "Contact voltage drop must be a finite number."),
    ],
)
def test_invalid_electrical_inputs_raise(voltage, current, load, reference, message):
    with pytest.raises(ValueError, match=message):
        compute_electrical_features(voltage, current, load, reference)


def test_reference_validation_rejects_bool_and_nonfinite():
    for value in (True, False, float("nan"), float("inf"), "x", None):
        with pytest.raises(ValueError, match="Reference resistance"):
            validate_reference_resistance(value)
    assert validate_electrical_inputs(1.0, 0.5, 12.0, 0.05) == (1.0, 0.5, 12.0, 0.05)


def test_features_never_use_ground_truth_fields():
    base = {
        "row_index": 0,
        "simulation_run_id": "S001-L12-Normal",
        "load_ohms": 12.0,
        "contact_voltage_v": 0.9,
        "current_a": 0.85,
        "contact_resistance_ohms": 0.05,
        "severity": "Normal",
        "label": 0,
        "ideal_contact_voltage_v": 0.9,
        "ideal_current_a": 0.85,
    }
    altered = {
        **base,
        "row_index": 1,
        "simulation_run_id": "S002-L12-Severe",
        "contact_resistance_ohms": 9.99,
        "severity": "Severe loose",
        "label": 1,
        "ideal_contact_voltage_v": 0.01,
        "ideal_current_a": 0.01,
        "group_id": "different",
    }
    first = compute_electrical_features(
        base["contact_voltage_v"], base["current_a"], base["load_ohms"], 0.05
    )
    second = compute_electrical_features(
        altered["contact_voltage_v"], altered["current_a"], altered["load_ohms"], 0.05
    )
    assert first == second
    for forbidden in ("label", "severity", "ideal_contact_voltage_v", "ideal_current_a", "contact_resistance_ohms"):
        assert forbidden not in first
        assert all(forbidden not in name for name in first)

    extraction = extract_features([base, altered], 0.05)
    assert extraction.frame.shape == (2, 7)
    assert extraction.frame.dtypes.eq(np.dtype("float64")).all()
    assert extraction.matrix.dtype == np.float64
    pd.testing.assert_frame_equal(
        extraction.frame.iloc[[0]].reset_index(drop=True),
        extraction.frame.iloc[[1]].reset_index(drop=True),
    )
    assert extraction.valid_count == 2
    assert extraction.invalid_count == 0


def test_extract_features_excludes_invalid_rows_and_counts_reasons():
    records = [
        {
            "id": 1,
            "row_index": 0,
            "simulation_run_id": "ok",
            "group_id": "g0",
            "seed": 0,
            "load_ohms": 12.0,
            "contact_voltage_v": 0.6,
            "current_a": 0.9,
            "severity": "Normal",
            "label": 0,
        },
        {
            "id": 2,
            "row_index": 1,
            "simulation_run_id": "bad-current",
            "load_ohms": 12.0,
            "contact_voltage_v": 0.6,
            "current_a": 0.0,
            "severity": "Early loose",
            "label": 1,
        },
        {
            "id": 3,
            "row_index": 2,
            "simulation_run_id": "bad-load",
            "load_ohms": -1.0,
            "contact_voltage_v": 0.6,
            "current_a": 0.9,
            "severity": "Early loose",
            "label": 1,
        },
        {
            "id": 4,
            "row_index": 3,
            "simulation_run_id": "unlabeled",
            "load_ohms": 12.0,
            "contact_voltage_v": 0.8,
            "current_a": 0.7,
            "severity": None,
            "label": None,
        },
    ]
    extraction = extract_features(records, 0.05)
    assert extraction.valid_count == 2
    assert extraction.invalid_count == 2
    assert extraction.invalid_reasons == {
        "Current must be greater than zero.": 1,
        "Load resistance must be greater than zero.": 1,
    }
    valid_ids = [record["simulation_run_id"] for record in extraction.valid_records]
    assert valid_ids == ["ok", "unlabeled"]
    assert extraction.valid_records[1]["label"] is None
    assert [record["label"] for record in extraction.valid_records] == [0, None]
    preview_by_run = {row["simulation_run_id"]: row for row in extraction.preview}
    assert preview_by_run["ok"]["valid"] is True
    assert preview_by_run["ok"]["actual_class"] == "Normal"
    assert preview_by_run["bad-current"]["valid"] is False
    assert preview_by_run["bad-current"]["features"] is None
    assert preview_by_run["unlabeled"]["actual_class"] is None


def test_empty_feature_frame_has_expected_columns():
    extraction = extract_features([{"contact_voltage_v": -1, "current_a": 1, "load_ohms": 1}], 0.05)
    assert extraction.valid_count == 0
    assert list(extraction.frame.columns) == list(FEATURE_NAMES)
    assert extraction.frame.empty
    assert extraction.matrix.shape == (0, 7)
    assert extraction.matrix.dtype == np.float64


def test_derive_analysis_row_valid_and_invalid():
    valid = derive_analysis_row(
        {
            "row_index": 4,
            "simulation_run_id": "r",
            "severity": "Normal",
            "label": 0,
            "load_ohms": 10.0,
            "contact_voltage_v": 1.5,
            "current_a": 2.0,
            "contact_resistance_ohms": 0.75,
        },
        0.05,
    )
    assert valid["valid"] is True
    assert valid["error"] is None
    assert valid["estimated_contact_resistance_ohm"] == pytest.approx(0.75)
    assert valid["load_normalized_resistance"] == pytest.approx(0.075)
    assert valid["resistance_ratio"] == pytest.approx(15.0)
    assert valid["contact_power_w"] == pytest.approx(3.0)

    invalid = derive_analysis_row(
        {
            "row_index": 5,
            "simulation_run_id": "bad",
            "load_ohms": 10.0,
            "contact_voltage_v": float("nan"),
            "current_a": 2.0,
        },
        0.05,
    )
    assert invalid["valid"] is False
    assert invalid["error"] == "Contact voltage drop must be a finite number."
    assert invalid["estimated_contact_resistance_ohm"] is None
    assert invalid["contact_power_w"] is None
    assert math.isnan(invalid["contact_voltage_v"])
