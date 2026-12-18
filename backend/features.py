"""Electrical feature engineering.

Only sensor-like electrical measurements are accepted as model inputs. Ground-truth
fields such as the actual sampled contact resistance and severity labels are
deliberately excluded from :func:`compute_electrical_features`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .config import FEATURE_LABELS, FEATURE_NAMES


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def validate_reference_resistance(value: Any) -> float:
    reference = _finite(value, "Reference resistance")
    if reference <= 0:
        raise ValueError("Reference resistance must be greater than zero.")
    return reference


def validate_electrical_inputs(
    contact_voltage_v: Any,
    current_a: Any,
    load_ohms: Any,
    reference_resistance_ohm: Any,
) -> tuple[float, float, float, float]:
    voltage = _finite(contact_voltage_v, "Contact voltage drop")
    current = _finite(current_a, "Current")
    load = _finite(load_ohms, "Load resistance")
    reference = validate_reference_resistance(reference_resistance_ohm)
    if voltage < 0:
        raise ValueError("Contact voltage drop must be nonnegative.")
    if current <= 0:
        raise ValueError("Current must be greater than zero.")
    if load <= 0:
        raise ValueError("Load resistance must be greater than zero.")
    return voltage, current, load, reference


def compute_electrical_features(
    contact_voltage_v: Any,
    current_a: Any,
    load_ohms: Any,
    reference_resistance_ohm: Any,
) -> dict[str, float]:
    """Compute the seven model features using float64 arithmetic.

    Estimations follow Ohm's law using measured contact voltage and current:
    R_est = V / I, R_norm = R_est / R_load, ratio = R_est / R_ref,
    power = I^2 * R_est.
    """
    voltage, current, load, reference = validate_electrical_inputs(
        contact_voltage_v, current_a, load_ohms, reference_resistance_ohm
    )
    estimated_r = voltage / current
    features = {
        "contact_voltage_v": voltage,
        "current_a": current,
        "estimated_contact_resistance_ohm": estimated_r,
        "load_ohms": load,
        "load_normalized_resistance": estimated_r / load,
        "resistance_ratio": estimated_r / reference,
        "contact_power_w": current * current * estimated_r,
    }
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError("Derived features are not finite for these measurements.")
    return {name: float(features[name]) for name in FEATURE_NAMES}


@dataclass
class FeatureExtraction:
    reference_resistance_ohm: float
    frame: pd.DataFrame
    valid_records: list[dict[str, Any]]
    preview: list[dict[str, Any]]
    invalid_count: int
    valid_count: int
    invalid_reasons: dict[str, int]

    @property
    def matrix(self) -> np.ndarray:
        return self.frame.to_numpy(dtype=np.float64, copy=True)

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([record["label"] for record in self.valid_records], dtype=np.int64)


def _as_dict(record: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(record, Mapping):
        return dict(record)
    return dict(record)


def extract_features(
    records: Iterable[Mapping[str, Any] | Any],
    reference_resistance_ohm: Any,
) -> FeatureExtraction:
    """Validate records and build a feature matrix without using ground truth."""
    reference = validate_reference_resistance(reference_resistance_ohm)
    feature_rows: list[dict[str, float]] = []
    valid_records: list[dict[str, Any]] = []
    preview: list[dict[str, Any]] = []
    invalid_reasons: dict[str, int] = {}

    for position, raw_record in enumerate(records):
        record = _as_dict(raw_record)
        row_index = record.get("row_index")
        display_index = row_index if isinstance(row_index, int) else position
        run_id = record.get("simulation_run_id") or f"row-{display_index}"
        base_preview = {
            "row_index": display_index,
            "simulation_run_id": run_id,
            "severity": record.get("severity"),
            "actual_label": record.get("label"),
            "actual_class": None,
            "features": None,
            "valid": False,
            "error": None,
        }
        try:
            features = compute_electrical_features(
                record.get("contact_voltage_v"),
                record.get("current_a"),
                record.get("load_ohms"),
                reference,
            )
        except ValueError as exc:
            reason = str(exc)
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
            base_preview["error"] = reason
            preview.append(base_preview)
            continue

        label = record.get("label")
        label_value = int(label) if isinstance(label, (int, np.integer)) and int(label) in (0, 1) else None
        actual_class = None if label_value is None else ("Normal" if label_value == 0 else "Faulty / Loose")
        entry = {
            "row_id": record.get("id"),
            "row_index": display_index,
            "simulation_run_id": run_id,
            "group_id": record.get("group_id") or f"row:{display_index}",
            "seed": record.get("seed"),
            "severity": record.get("severity"),
            "label": label_value,
            "load_ohms": float(record.get("load_ohms")),
            "record": record,
            "features": features,
        }
        valid_records.append(entry)
        feature_rows.append(features)
        base_preview.update(
            {
                "actual_label": label_value,
                "actual_class": actual_class,
                "features": features,
                "valid": True,
            }
        )
        preview.append(base_preview)

    frame = pd.DataFrame(feature_rows, columns=list(FEATURE_NAMES), dtype="float64")
    if not feature_rows:
        frame = pd.DataFrame({name: pd.Series(dtype="float64") for name in FEATURE_NAMES})

    return FeatureExtraction(
        reference_resistance_ohm=reference,
        frame=frame,
        valid_records=valid_records,
        preview=preview,
        invalid_count=len(preview) - len(valid_records),
        valid_count=len(valid_records),
        invalid_reasons=invalid_reasons,
    )


def feature_metadata() -> list[dict[str, str]]:
    return [
        {"name": name, "label": label}
        for name, label in zip(FEATURE_NAMES, FEATURE_LABELS, strict=True)
    ]


def derive_analysis_row(record: Mapping[str, Any] | Any, reference_resistance_ohm: Any) -> dict[str, Any]:
    """Return an electrical measurement row plus derived values (or nulls)."""
    item = _as_dict(record)
    base = {
        "row_index": item.get("row_index"),
        "simulation_run_id": item.get("simulation_run_id"),
        "severity": item.get("severity"),
        "label": item.get("label"),
        "load_ohms": item.get("load_ohms"),
        "contact_voltage_v": item.get("contact_voltage_v"),
        "current_a": item.get("current_a"),
        "contact_resistance_ohms": item.get("contact_resistance_ohms"),
        "valid": False,
        "error": None,
        "estimated_contact_resistance_ohm": None,
        "load_normalized_resistance": None,
        "resistance_ratio": None,
        "contact_power_w": None,
    }
    try:
        features = compute_electrical_features(
            item.get("contact_voltage_v"),
            item.get("current_a"),
            item.get("load_ohms"),
            reference_resistance_ohm,
        )
    except ValueError as exc:
        base["error"] = str(exc)
        return base
    base.update(
        {
            "valid": True,
            "estimated_contact_resistance_ohm": features["estimated_contact_resistance_ohm"],
            "load_normalized_resistance": features["load_normalized_resistance"],
            "resistance_ratio": features["resistance_ratio"],
            "contact_power_w": features["contact_power_w"],
        }
    )
    return base
