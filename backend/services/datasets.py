"""Dataset import, validation, persistence, analysis, and export services."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

import pandas as pd

from ..config import (
    CLASS_LABELS,
    FEATURE_LABELS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    MAX_CSV_BYTES,
    MAX_DATASET_ROWS,
    SEVERITIES,
)
from ..database import Database, get_setting, set_setting
from ..errors import NotFoundError, ValidationAppError
from ..features import (
    derive_analysis_row,
    extract_features,
    feature_metadata,
    validate_reference_resistance,
)

# Alias table normalized through _normalize_header before lookup.
_ALIASES: dict[str, tuple[str, ...]] = {
    "simulation_run_id": ("simulation_run_id", "run_id", "run"),
    "group_id": ("group_id", "group", "run_group"),
    "seed": ("seed", "run_seed", "random_seed"),
    "severity": ("severity", "condition"),
    "label": ("label", "target", "binary_label"),
    "load_ohms": ("load_ohms", "load_resistance_ohms", "load", "load_resistance", "load_ohm"),
    "contact_resistance_ohms": (
        "contact_resistance_ohms",
        "actual_contact_resistance_ohms",
        "actual_contact_r_ohms",
        "contact_r_ohms",
        "actualr",
        "contactresistanceohms",
    ),
    "contact_voltage_v": (
        "contact_voltage_v",
        "contact_voltage_drop_v",
        "contact_delta_v_v",
        "contact_dv_v",
        "measured_contact_voltage_v",
        "contactvoltagev",
        "contactv",
    ),
    "current_a": ("current_a", "measured_current_a", "current", "currenta"),
    "ideal_contact_voltage_v": ("ideal_contact_voltage_v", "ideal_contact_voltage", "idealvoltagev", "idealv"),
    "ideal_current_a": ("ideal_current_a", "ideal_current", "ideali", "idealcurrenta"),
    "voltage_noise_mv": ("voltage_noise_mv", "voltage_noise", "voltagenoise", "voltagenoisemv"),
    "current_noise_ma": ("current_noise_ma", "current_noise", "currentnoise", "currentnoisema"),
}

_ALIAS_LOOKUP: dict[str, str] = {
    alias: canonical for canonical, aliases in _ALIASES.items() for alias in aliases
}

_NORMALIZED_TEXT = {
    "normal": ("Normal", 0),
    "n": ("Normal", 0),
    "0": ("Normal", 0),
    "0.0": ("Normal", 0),
    "false": ("Normal", 0),
    "healthy": ("Normal", 0),
    "ok": ("Normal", 0),
    "early loose": ("Early loose", 1),
    "early_loose": ("Early loose", 1),
    "earlyloose": ("Early loose", 1),
    "early": ("Early loose", 1),
    "moderate loose": ("Moderate loose", 1),
    "moderate_loose": ("Moderate loose", 1),
    "moderateloose": ("Moderate loose", 1),
    "moderate": ("Moderate loose", 1),
    "severe loose": ("Severe loose", 1),
    "severe_loose": ("Severe loose", 1),
    "severeloose": ("Severe loose", 1),
    "severe": ("Severe loose", 1),
    "faulty / loose": ("Faulty / Loose", 1),
    "faulty/loose": ("Faulty / Loose", 1),
    "faulty_loose": ("Faulty / Loose", 1),
    "faulty": ("Faulty / Loose", 1),
    "loose": ("Faulty / Loose", 1),
    "fault": ("Faulty / Loose", 1),
    "1": ("Faulty / Loose", 1),
    "1.0": ("Faulty / Loose", 1),
    "true": ("Faulty / Loose", 1),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_header(value: str) -> str:
    cleaned = str(value).replace("\ufeff", "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _parse_number(
    value: Any,
    field: str,
    row_number: int,
    *,
    required: bool = False,
    minimum: float | None = None,
    strict_minimum: bool = False,
    maximum: float | None = None,
) -> float | None:
    if value is None or _clean_text(value) == "":
        if required:
            raise ValidationAppError(f"CSV row {row_number}: {field} is required.")
        return None
    if isinstance(value, bool):
        raise ValidationAppError(f"CSV row {row_number}: {field} must be numeric.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationAppError(f"CSV row {row_number}: {field} must be numeric.") from exc
    if not math.isfinite(parsed):
        raise ValidationAppError(f"CSV row {row_number}: {field} must be finite.")
    if minimum is not None:
        if strict_minimum and parsed <= minimum:
            raise ValidationAppError(f"CSV row {row_number}: {field} must be greater than {minimum:g}.")
        if not strict_minimum and parsed < minimum:
            raise ValidationAppError(f"CSV row {row_number}: {field} must be at least {minimum:g}.")
    if maximum is not None and parsed > maximum:
        raise ValidationAppError(f"CSV row {row_number}: {field} must be at most {maximum:g}.")
    if parsed == 0:
        parsed = 0.0
    return float(parsed)


def _parse_seed(value: Any, row_number: int) -> int | None:
    if value is None or _clean_text(value) == "":
        return None
    parsed = _parse_number(value, "seed", row_number, required=False)
    assert parsed is not None
    if parsed != int(parsed) or parsed < 0:
        raise ValidationAppError(f"CSV row {row_number}: seed must be a nonnegative integer.")
    return int(parsed)


def _parse_label_text(value: str, row_number: int, field_name: str = "severity/label") -> tuple[str, int]:
    key = re.sub(r"\s+", " ", value.strip().lower())
    if key in _NORMALIZED_TEXT:
        return _NORMALIZED_TEXT[key]
    key_underscore = re.sub(r"[\s/]+", "_", value.strip().lower())
    if key_underscore in _NORMALIZED_TEXT:
        return _NORMALIZED_TEXT[key_underscore]
    raise ValidationAppError(
        f"CSV row {row_number}: unknown {field_name} '{value}'. "
        "Use Normal, Early loose, Moderate loose, Severe loose, Faulty / Loose, or 0/1."
    )


def _derive_group_id(explicit_group: str, seed: int | None, run_id: str, row_index: int) -> str:
    if explicit_group:
        return f"explicit:{explicit_group}"
    if seed is not None:
        return f"seed:{seed}"
    match = re.match(r"^(S\d+)(?:-|$)", run_id, flags=re.IGNORECASE)
    if match:
        return f"run:{match.group(1).upper()}"
    if run_id and not run_id.startswith("imported-"):
        return f"run:{run_id}"
    return f"row:{row_index}"


def normalize_record(raw: Mapping[str, Any], row_index: int, *, expect_labels: bool) -> dict[str, Any]:
    """Validate one record and return a canonical, typed row dictionary."""
    row_number = row_index + 2
    run_id = _clean_text(raw.get("simulation_run_id")) or f"imported-{row_index + 1}"
    explicit_group = _clean_text(raw.get("group_id"))
    seed = _parse_seed(raw.get("seed"), row_number)
    load = _parse_number(raw.get("load_ohms"), "load_ohms", row_number, required=True, minimum=0, strict_minimum=True)
    voltage = _parse_number(
        raw.get("contact_voltage_v"), "contact_voltage_v", row_number, required=True, minimum=0
    )
    current = _parse_number(
        raw.get("current_a"), "current_a", row_number, required=True, minimum=0, strict_minimum=True
    )
    actual_r = _parse_number(
        raw.get("contact_resistance_ohms"), "contact_resistance_ohms", row_number, minimum=0
    )
    ideal_v = _parse_number(raw.get("ideal_contact_voltage_v"), "ideal_contact_voltage_v", row_number, minimum=0)
    ideal_i = _parse_number(raw.get("ideal_current_a"), "ideal_current_a", row_number, minimum=0)
    voltage_noise = _parse_number(raw.get("voltage_noise_mv"), "voltage_noise_mv", row_number, minimum=0)
    current_noise = _parse_number(raw.get("current_noise_ma"), "current_noise_ma", row_number, minimum=0)

    severity_text = _clean_text(raw.get("severity"))
    label_text = _clean_text(raw.get("label"))
    if expect_labels and not severity_text and not label_text:
        raise ValidationAppError(f"CSV row {row_number}: severity or label is required for a labeled dataset.")

    severity: str | None = None
    label: int | None = None
    from_severity: tuple[str, int] | None = None
    from_label: tuple[str, int] | None = None
    if severity_text:
        from_severity = _parse_label_text(severity_text, row_number, "severity")
    if label_text:
        from_label = _parse_label_text(label_text, row_number, "label")
    if from_severity and from_label:
        if from_severity[1] != from_label[1]:
            raise ValidationAppError(
                f"CSV row {row_number}: severity '{severity_text}' conflicts with label '{label_text}'."
            )
        severity, label = from_severity
        if from_severity[0] == "Normal" and from_label[0] != "Normal":
            severity = from_label[0]
    elif from_severity:
        severity, label = from_severity
    elif from_label:
        severity, label = from_label

    assert load is not None and voltage is not None and current is not None
    return {
        "simulation_run_id": run_id,
        "group_id": _derive_group_id(explicit_group, seed, run_id, row_index),
        "seed": seed,
        "severity": severity,
        "label": label,
        "load_ohms": float(load),
        "contact_resistance_ohms": actual_r,
        "contact_voltage_v": float(voltage),
        "current_a": float(current),
        "ideal_contact_voltage_v": ideal_v,
        "ideal_current_a": ideal_i,
        "voltage_noise_mv": voltage_noise,
        "current_noise_ma": current_noise,
    }


def normalize_records(
    records: Iterable[Mapping[str, Any]], *, expect_labels: bool
) -> tuple[list[dict[str, Any]], bool]:
    normalized: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if index >= MAX_DATASET_ROWS:
            raise ValidationAppError(f"Dataset exceeds the maximum of {MAX_DATASET_ROWS} records.")
        normalized.append(normalize_record(record, index, expect_labels=expect_labels))
    if not normalized:
        raise ValidationAppError("Dataset must contain at least one record.")
    has_labels = all(row["label"] is not None for row in normalized)
    if expect_labels and not has_labels:
        raise ValidationAppError("Labeled dataset contains missing labels.")
    return normalized, has_labels


def compute_content_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    fields = (
        "simulation_run_id",
        "group_id",
        "seed",
        "severity",
        "label",
        "load_ohms",
        "contact_resistance_ohms",
        "contact_voltage_v",
        "current_a",
        "ideal_contact_voltage_v",
        "ideal_current_a",
        "voltage_noise_mv",
        "current_noise_ma",
    )
    canonical = [{field: row.get(field) for field in fields} for row in rows]
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _class_distribution(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    normal = sum(1 for row in rows if row.get("label") == 0)
    faulty = sum(1 for row in rows if row.get("label") == 1)
    return {"Normal": normal, "Faulty / Loose": faulty}


def _insert_dataset(
    db: Database,
    *,
    name: str,
    source: str,
    rows: list[dict[str, Any]],
    labeled: bool,
    origin: dict[str, Any] | None = None,
    dataset_id: str | None = None,
    make_active: bool = True,
) -> str:
    if not rows:
        raise ValidationAppError("Dataset must contain at least one record.")
    content_hash = compute_content_hash(rows)
    now = utc_now()
    identifier = dataset_id or f"ds-{uuid.uuid4().hex[:12]}"
    distribution = _class_distribution(rows)
    values = [
        (
            row["row_index"] if "row_index" in row else index,
            row["simulation_run_id"],
            row["group_id"],
            row["seed"],
            row["severity"],
            row["label"],
            row["load_ohms"],
            row["contact_resistance_ohms"],
            row["contact_voltage_v"],
            row["current_a"],
            row["ideal_contact_voltage_v"],
            row["ideal_current_a"],
            row["voltage_noise_mv"],
            row["current_noise_ma"],
        )
        for index, row in enumerate(rows)
    ]
    with db.connection() as connection:
        connection.execute(
            """
            INSERT INTO datasets(
                id, name, source, origin_json, content_hash, version, row_count,
                labeled, class_distribution_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
            """,
            (
                identifier,
                name or "Imported dataset",
                source,
                json.dumps(origin or {}, ensure_ascii=False),
                content_hash,
                len(rows),
                1 if labeled else 0,
                json.dumps(distribution),
                now,
                now,
            ),
        )
        connection.executemany(
            """
            INSERT INTO dataset_rows(
                dataset_id, row_index, simulation_run_id, group_id, seed, severity, label,
                load_ohms, contact_resistance_ohms, contact_voltage_v, current_a,
                ideal_contact_voltage_v, ideal_current_a, voltage_noise_mv, current_noise_ma
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [(identifier, *value) for value in values],
        )
        if make_active:
            set_setting(connection, "active_dataset_id", identifier)
    return identifier


def create_dataset(
    db: Database,
    *,
    name: str,
    rows: Iterable[Mapping[str, Any]],
    source: str,
    origin: dict[str, Any] | None = None,
    expect_labels: bool = True,
) -> dict[str, Any]:
    normalized, labeled = normalize_records(rows, expect_labels=expect_labels)
    dataset_id = _insert_dataset(
        db, name=name, source=source, rows=normalized, labeled=labeled, origin=origin
    )
    return get_dataset(db, dataset_id)


def parse_csv_text(text: str, *, default_name: str = "Imported dataset") -> tuple[list[dict[str, Any]], bool]:
    """Parse electrical CSV text with alias-aware headers and row validation."""
    if not isinstance(text, str) or not text.strip():
        raise ValidationAppError("CSV file is empty.")
    if len(text.encode("utf-8")) > MAX_CSV_BYTES:
        raise ValidationAppError("CSV file exceeds the 10 MB upload limit.")
    try:
        frame = pd.read_csv(
            io.StringIO(text.lstrip("\ufeff")),
            dtype=str,
            keep_default_na=False,
            skip_blank_lines=True,
        )
    except pd.errors.EmptyDataError as exc:
        raise ValidationAppError("CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValidationAppError(f"CSV could not be parsed: {exc}") from exc
    if frame.empty:
        raise ValidationAppError("CSV must include a header and at least one data row.")
    if len(frame) > MAX_DATASET_ROWS:
        raise ValidationAppError(f"CSV exceeds the maximum of {MAX_DATASET_ROWS} records.")

    column_map: dict[str, str] = {}
    for original in frame.columns:
        normalized = _normalize_header(original)
        canonical = _ALIAS_LOOKUP.get(normalized)
        if canonical is None:
            continue
        if canonical in column_map and column_map[canonical] != original:
            raise ValidationAppError(
                f"CSV contains duplicate columns mapping to '{canonical}': "
                f"'{column_map[canonical]}' and '{original}'."
            )
        column_map[canonical] = original
    for required in ("load_ohms", "contact_voltage_v", "current_a"):
        if required not in column_map:
            raise ValidationAppError(f"CSV is missing required column: {required}.")

    has_label_columns = "severity" in column_map or "label" in column_map
    records: list[dict[str, Any]] = []
    for position, (_, series) in enumerate(frame.iterrows()):
        raw: dict[str, Any] = {}
        row_values = {column: series[column] for column in frame.columns}
        if all(_clean_text(value) == "" for value in row_values.values()):
            continue
        for canonical, original in column_map.items():
            raw[canonical] = row_values[original]
        records.append(normalize_record(raw, len(records), expect_labels=has_label_columns))
    if not records:
        raise ValidationAppError("CSV contains no data rows.")
    labeled = all(row["label"] is not None for row in records)
    return records, labeled


def import_csv_dataset(
    db: Database,
    text: str,
    *,
    name: str = "Imported dataset",
    source: str = "CSV import",
) -> dict[str, Any]:
    rows, labeled = parse_csv_text(text, default_name=name)
    dataset_id = _insert_dataset(db, name=name, source=source, rows=rows, labeled=labeled, origin={"format": "csv"})
    return get_dataset(db, dataset_id)


def replace_dataset_rows(
    db: Database,
    dataset_id: str,
    rows: Iterable[Mapping[str, Any]],
    *,
    source: str,
    origin: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replace source data, bump version, and invalidate existing models."""
    normalized, labeled = normalize_records(rows, expect_labels=True)
    content_hash = compute_content_hash(normalized)
    now = utc_now()
    distribution = _class_distribution(normalized)
    with db.connection() as connection:
        existing = connection.execute("SELECT id, version FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if existing is None:
            raise NotFoundError("Dataset not found.")
        connection.execute("DELETE FROM dataset_rows WHERE dataset_id = ?", (dataset_id,))
        connection.executemany(
            """
            INSERT INTO dataset_rows(
                dataset_id, row_index, simulation_run_id, group_id, seed, severity, label,
                load_ohms, contact_resistance_ohms, contact_voltage_v, current_a,
                ideal_contact_voltage_v, ideal_current_a, voltage_noise_mv, current_noise_ma
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    dataset_id,
                    index,
                    row["simulation_run_id"],
                    row["group_id"],
                    row["seed"],
                    row["severity"],
                    row["label"],
                    row["load_ohms"],
                    row["contact_resistance_ohms"],
                    row["contact_voltage_v"],
                    row["current_a"],
                    row["ideal_contact_voltage_v"],
                    row["ideal_current_a"],
                    row["voltage_noise_mv"],
                    row["current_noise_ma"],
                )
                for index, row in enumerate(normalized)
            ],
        )
        connection.execute(
            """
            UPDATE datasets
               SET source = ?, origin_json = ?, content_hash = ?, version = version + 1,
                   row_count = ?, labeled = ?, class_distribution_json = ?, updated_at = ?
             WHERE id = ?
            """,
            (
                source,
                json.dumps(origin or {}, ensure_ascii=False),
                content_hash,
                len(normalized),
                1 if labeled else 0,
                json.dumps(distribution),
                now,
                dataset_id,
            ),
        )
        connection.execute(
            "UPDATE models SET stale = 1, stale_reason = ? WHERE dataset_id = ? AND stale = 0",
            ("Source dataset data changed; retrain required.", dataset_id),
        )
    return get_dataset(db, dataset_id)


def import_csv_replacement(db: Database, dataset_id: str, text: str, *, source: str = "CSV replacement") -> dict[str, Any]:
    rows, _ = parse_csv_text(text)
    return replace_dataset_rows(db, dataset_id, rows, source=source, origin={"format": "csv"})


def get_active_dataset_id(db: Database) -> str | None:
    with db.connection() as connection:
        active = get_setting(connection, "active_dataset_id")
        if active is None:
            return None
        exists = connection.execute("SELECT 1 FROM datasets WHERE id = ?", (active,)).fetchone()
        if exists is None:
            set_setting(connection, "active_dataset_id", None)
            return None
        return str(active)


def activate_dataset(db: Database, dataset_id: str) -> dict[str, Any]:
    with db.connection() as connection:
        exists = connection.execute("SELECT 1 FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if exists is None:
            raise NotFoundError("Dataset not found.")
        set_setting(connection, "active_dataset_id", dataset_id)
    return get_dataset(db, dataset_id)


def serialize_dataset(row: Mapping[str, Any], active_id: str | None) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "source": row["source"],
        "origin": json.loads(row["origin_json"] or "{}"),
        "content_hash": row["content_hash"],
        "version": int(row["version"]),
        "row_count": int(row["row_count"]),
        "labeled": bool(row["labeled"]),
        "class_distribution": json.loads(row["class_distribution_json"] or "{}"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "active": row["id"] == active_id,
    }


def list_datasets(db: Database) -> list[dict[str, Any]]:
    active = get_active_dataset_id(db)
    with db.connection() as connection:
        rows = connection.execute("SELECT * FROM datasets ORDER BY created_at DESC, id DESC").fetchall()
    return [serialize_dataset(row, active) for row in rows]


def _dataset_row_to_dict(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "row_index": int(row["row_index"]),
        "simulation_run_id": row["simulation_run_id"],
        "group_id": row["group_id"],
        "seed": row["seed"],
        "severity": row["severity"],
        "label": row["label"],
        "load_ohms": row["load_ohms"],
        "contact_resistance_ohms": row["contact_resistance_ohms"],
        "contact_voltage_v": row["contact_voltage_v"],
        "current_a": row["current_a"],
        "ideal_contact_voltage_v": row["ideal_contact_voltage_v"],
        "ideal_current_a": row["ideal_current_a"],
        "voltage_noise_mv": row["voltage_noise_mv"],
        "current_noise_ma": row["current_noise_ma"],
    }


def get_dataset(db: Database, dataset_id: str, *, limit: int | None = None, offset: int = 0) -> dict[str, Any]:
    active = get_active_dataset_id(db)
    with db.connection() as connection:
        meta = connection.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if meta is None:
            raise NotFoundError("Dataset not found.")
        query = "SELECT * FROM dataset_rows WHERE dataset_id = ? ORDER BY row_index"
        params: list[Any] = [dataset_id]
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([max(0, int(limit)), max(0, int(offset))])
        rows = connection.execute(query, params).fetchall()
    payload = serialize_dataset(meta, active)
    payload["rows"] = [_dataset_row_to_dict(row) for row in rows]
    payload["returned_rows"] = len(rows)
    return payload


def delete_dataset(db: Database, dataset_id: str) -> None:
    with db.connection() as connection:
        existing = connection.execute("SELECT 1 FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if existing is None:
            raise NotFoundError("Dataset not found.")
        connection.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        active = get_setting(connection, "active_dataset_id")
        if active == dataset_id:
            set_setting(connection, "active_dataset_id", None)


def fetch_dataset_rows(db: Database, dataset_id: str) -> list[dict[str, Any]]:
    with db.connection() as connection:
        exists = connection.execute("SELECT 1 FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if exists is None:
            raise NotFoundError("Dataset not found.")
        rows = connection.execute(
            "SELECT * FROM dataset_rows WHERE dataset_id = ? ORDER BY row_index", (dataset_id,)
        ).fetchall()
    return [_dataset_row_to_dict(row) for row in rows]


def build_analysis(db: Database, dataset_id: str, reference_resistance_ohm: Any) -> dict[str, Any]:
    reference = validate_reference_resistance(reference_resistance_ohm)
    dataset = get_dataset(db, dataset_id, limit=0)
    rows = fetch_dataset_rows(db, dataset_id)
    derived = [derive_analysis_row(row, reference) for row in rows]
    valid = [row for row in derived if row["valid"]]
    invalid_reasons: dict[str, int] = {}
    for row in derived:
        if not row["valid"]:
            reason = row.get("error") or "Unknown validation error"
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1

    severities_present = {row["severity"] for row in valid if row.get("severity")}
    ordered_severities = [name for name in SEVERITIES if name in severities_present] + sorted(
        severities_present - set(SEVERITIES)
    )
    load_values = sorted({float(row["load_ohms"]) for row in valid})
    chart_rows: list[dict[str, Any]] = []
    for load in load_values:
        for severity in ordered_severities:
            subset = [row for row in valid if float(row["load_ohms"]) == load and row.get("severity") == severity]
            if not subset:
                continue
            count = len(subset)
            chart_rows.append(
                {
                    "load_ohms": load,
                    "severity": severity,
                    "records": count,
                    "mean_contact_voltage_v": float(sum(row["contact_voltage_v"] for row in subset) / count),
                    "mean_current_a": float(sum(row["current_a"] for row in subset) / count),
                    "mean_estimated_contact_resistance_ohm": float(
                        sum(row["estimated_contact_resistance_ohm"] for row in subset) / count
                    ),
                }
            )
    return {
        "dataset": dataset,
        "reference_resistance_ohm": reference,
        "summary": {
            "total_records": len(derived),
            "valid_records": len(valid),
            "invalid_records": len(derived) - len(valid),
            "invalid_reasons": invalid_reasons,
        },
        "severities": ordered_severities,
        "chart_rows": chart_rows,
        "derived_rows": derived,
        "derived_total": len(derived),
    }


def build_feature_preview(db: Database, dataset_id: str, *, limit: int = 500) -> dict[str, Any]:
    reference = get_reference_resistance(db)
    rows = fetch_dataset_rows(db, dataset_id)
    extraction = extract_features(rows, reference)
    active_preview = [row for row in extraction.preview if row["valid"]][: max(0, int(limit))]
    with db.connection() as connection:
        meta = connection.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if meta is None:
            raise NotFoundError("Dataset not found.")
    class_distribution = {
        "Normal": sum(1 for record in extraction.valid_records if record["label"] == 0),
        "Faulty / Loose": sum(1 for record in extraction.valid_records if record["label"] == 1),
        "unlabeled": sum(1 for record in extraction.valid_records if record["label"] is None),
    }
    return {
        "dataset_id": dataset_id,
        "dataset_name": meta["name"],
        "reference_resistance_ohm": extraction.reference_resistance_ohm,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "features": feature_metadata(),
        "total_records": len(rows),
        "valid_records": extraction.valid_count,
        "invalid_records": extraction.invalid_count,
        "invalid_reasons": extraction.invalid_reasons,
        "class_distribution": class_distribution,
        "preview": active_preview,
        "preview_total": extraction.valid_count,
    }


def get_reference_resistance(db: Database) -> float:
    with db.connection() as connection:
        stored = get_setting(connection, "reference_resistance_ohm", None)
    if stored is None:
        return 0.05
    try:
        return validate_reference_resistance(stored)
    except ValueError:
        return 0.05


def set_reference_resistance(db: Database, value: Any) -> tuple[float, int]:
    try:
        reference = validate_reference_resistance(value)
    except ValueError as exc:
        raise ValidationAppError(str(exc)) from exc
    with db.connection() as connection:
        previous = get_setting(connection, "reference_resistance_ohm", None)
        if previous is not None and float(previous) == reference:
            return reference, 0
        set_setting(connection, "reference_resistance_ohm", reference)
        cursor = connection.execute(
            "UPDATE models SET stale = 1, stale_reason = ? WHERE stale = 0",
            (
                f"Reference resistance changed from {previous} Ω to {reference} Ω; retrain to update resistance-ratio features.",
            ),
        )
        invalidated = int(cursor.rowcount)
    return reference, invalidated


def export_dataset_csv(db: Database, dataset_id: str) -> str:
    """Export raw + derived columns using canonical headers that re-import cleanly."""
    dataset = get_dataset(db, dataset_id, limit=0)
    reference = get_reference_resistance(db)
    raw_rows = fetch_dataset_rows(db, dataset_id)
    derived_rows = [derive_analysis_row(row, reference) for row in raw_rows]
    columns = [
        "simulation_run_id",
        "group_id",
        "seed",
        "severity",
        "label",
        "load_ohms",
        "contact_resistance_ohms",
        "contact_voltage_v",
        "current_a",
        "ideal_contact_voltage_v",
        "ideal_current_a",
        "voltage_noise_mv",
        "current_noise_ma",
        "estimated_contact_resistance_ohm",
        "load_normalized_resistance",
        "resistance_ratio",
        "contact_power_w",
    ]
    export_rows: list[dict[str, Any]] = []
    for raw, derived in zip(raw_rows, derived_rows, strict=True):
        export_rows.append(
            {
                "simulation_run_id": raw["simulation_run_id"],
                "group_id": raw["group_id"],
                "seed": "" if raw["seed"] is None else int(raw["seed"]),
                "severity": "" if raw["severity"] is None else raw["severity"],
                "label": "" if raw["label"] is None else int(raw["label"]),
                "load_ohms": raw["load_ohms"],
                "contact_resistance_ohms": raw["contact_resistance_ohms"],
                "contact_voltage_v": raw["contact_voltage_v"],
                "current_a": raw["current_a"],
                "ideal_contact_voltage_v": raw["ideal_contact_voltage_v"],
                "ideal_current_a": raw["ideal_current_a"],
                "voltage_noise_mv": raw["voltage_noise_mv"],
                "current_noise_ma": raw["current_noise_ma"],
                "estimated_contact_resistance_ohm": derived["estimated_contact_resistance_ohm"],
                "load_normalized_resistance": derived["load_normalized_resistance"],
                "resistance_ratio": derived["resistance_ratio"],
                "contact_power_w": derived["contact_power_w"],
            }
        )
    frame = pd.DataFrame(export_rows, columns=columns)
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue()
