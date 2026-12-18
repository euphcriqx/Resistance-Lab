"""Model training, persistence, evaluation, tree export, and inference."""
from __future__ import annotations

import io
import json
import platform
import uuid
from importlib import metadata
from typing import Any, Literal, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from ..config import (
    CLASS_LABELS,
    FEATURE_LABELS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    MAX_TREE_DEPTH,
)
from ..database import Database, get_setting
from ..errors import ConflictError, NotFoundError, ValidationAppError
from ..evaluation import (
    binary_metrics,
    build_analytical_summary,
    class_name,
    per_load_metrics,
    prediction_counts,
)
from ..features import compute_electrical_features, extract_features, feature_metadata
from ..schemas import MeasurementRecord, TrainingRequest
from ..splitting import grouped_stratified_split
from .datasets import (
    fetch_dataset_rows,
    get_reference_resistance,
    parse_csv_text,
    utc_now,
)

CLASSIFIER_DISPLAY = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}


def library_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": metadata.version("joblib"),
    }
    return versions


def _display_name(classifier: str) -> str:
    return CLASSIFIER_DISPLAY.get(classifier, classifier)


def _hyperparameters(request: TrainingRequest) -> dict[str, Any]:
    if request.classifier == "decision_tree":
        return {
            "criterion": request.criterion,
            "max_depth": request.max_depth,
            "min_samples_split": request.min_samples_split,
            "min_samples_leaf": request.min_samples_leaf,
            "max_features": request.max_features,
            "class_weight": request.class_weight,
            "ccp_alpha": request.ccp_alpha,
            "min_impurity_decrease": request.min_impurity_decrease,
            "random_state": request.split_seed,
        }
    return {
        "n_estimators": request.n_estimators,
        "criterion": request.criterion,
        "max_depth": request.max_depth,
        "min_samples_split": request.min_samples_split,
        "min_samples_leaf": request.min_samples_leaf,
        "max_features": request.max_features,
        "class_weight": request.class_weight,
        "ccp_alpha": request.ccp_alpha,
        "min_impurity_decrease": request.min_impurity_decrease,
        "random_state": request.split_seed,
        "n_jobs": 1,
    }


def build_estimator(classifier: str, hyperparams: Mapping[str, Any]) -> DecisionTreeClassifier | RandomForestClassifier:
    parameters = dict(hyperparams)
    if classifier == "decision_tree":
        return DecisionTreeClassifier(**parameters)
    if classifier == "random_forest":
        return RandomForestClassifier(**parameters)
    raise ValidationAppError(f"Unsupported classifier: {classifier}")


def predict_probability_faulty(estimator: Any, features: np.ndarray) -> np.ndarray:
    probabilities = estimator.predict_proba(features)
    classes = list(estimator.classes_)
    if 1 not in classes:
        return np.zeros(len(features), dtype=np.float64)
    positive_index = classes.index(1)
    return np.asarray(probabilities[:, positive_index], dtype=np.float64)


def export_decision_tree(estimator: DecisionTreeClassifier, feature_labels: Sequence[str]) -> dict[str, Any]:
    """Serialize the fitted sklearn tree into a JSON-friendly nested structure.

    Sklearn stores class proportions at each node. When class weights are used,
    the node sample counts and class counts in this export are class-weighted
    (matching the estimator's leaf decision rule) and flagged with
    ``class_weighted``. Without class weights they equal raw counts.
    """
    tree = estimator.tree_
    node_count = int(tree.node_count)
    max_depth = int(tree.max_depth)
    class_weighted = estimator.class_weight is not None
    next_id = 0

    def build(node_index: int) -> dict[str, Any]:
        nonlocal next_id
        node_id = next_id
        next_id += 1
        weighted_samples = float(tree.weighted_n_node_samples[node_index])
        raw_value = tree.value[node_index]
        # sklearn stores class proportions in tree.value; convert to counts.
        if np.ndim(raw_value) > 1:
            proportions = np.asarray(raw_value[0], dtype=np.float64)
        else:
            proportions = np.asarray([raw_value], dtype=np.float64)
        counts = [int(round(float(prop) * weighted_samples)) for prop in proportions[:2]]
        while len(counts) < 2:
            counts.append(0)
        predicted_class = int(np.argmax(proportions[:2])) if np.sum(proportions[:2]) else 0
        samples = sum(counts) if class_weighted else int(tree.n_node_samples[node_index])
        left_index = int(tree.children_left[node_index])
        right_index = int(tree.children_right[node_index])
        feature_index = int(tree.feature[node_index])
        node: dict[str, Any] = {
            "id": node_id,
            "feature_index": None if feature_index < 0 else feature_index,
            "feature": None if feature_index < 0 else FEATURE_NAMES[feature_index],
            "feature_label": None if feature_index < 0 else feature_labels[feature_index],
            "threshold": None if feature_index < 0 else float(tree.threshold[node_index]),
            "impurity": float(tree.impurity[node_index]),
            "samples": samples,
            "counts": counts,
            "value": [counts[0], counts[1]],
            "predicted_class": predicted_class,
            "predicted_label": class_name(predicted_class),
            "left": None,
            "right": None,
        }
        if left_index != -1 and feature_index >= 0:
            node["left"] = build(left_index)
            node["right"] = build(right_index)
        return node

    root = build(0)
    return {
        "node_count": node_count,
        "max_depth": max_depth,
        "leaf_count": int(estimator.get_n_leaves()),
        "class_weighted": class_weighted,
        "root": root,
    }


def _check_freshness(connection: Any, row: Any) -> Any:
    if bool(row["stale"]):
        return row
    reason: str | None = None
    dataset = connection.execute(
        "SELECT content_hash, version FROM datasets WHERE id = ?", (row["dataset_id"],)
    ).fetchone()
    if dataset is None:
        reason = "Source dataset no longer exists."
    elif dataset["content_hash"] != row["dataset_hash"]:
        reason = "Source dataset data changed; retrain required."
    elif row["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        reason = "Feature schema changed; retrain required."
    else:
        feature_config = json.loads(row["feature_config_json"] or "{}")
        stored_reference = feature_config.get("reference_resistance_ohm")
        setting_row = connection.execute(
            "SELECT value FROM settings WHERE key = 'reference_resistance_ohm'"
        ).fetchone()
        current_reference = json.loads(setting_row["value"]) if setting_row else 0.05
        if stored_reference is None or float(stored_reference) != float(current_reference):
            reason = "Reference resistance changed; retrain required."
    if reason:
        connection.execute(
            "UPDATE models SET stale = 1, stale_reason = ? WHERE id = ?", (reason, row["id"])
        )
        return connection.execute("SELECT * FROM models WHERE id = ?", (row["id"],)).fetchone()
    return row


def _get_model_row(db: Database, model_id: str) -> Mapping[str, Any]:
    with db.connection() as connection:
        row = connection.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            raise NotFoundError("Model not found.")
        row = _check_freshness(connection, row)
        return dict(row)


def serialize_model(row: Mapping[str, Any], *, include_tree: bool = True) -> dict[str, Any]:
    stale = bool(row["stale"])
    feature_config = json.loads(row["feature_config_json"] or "{}")
    split_summary = json.loads(row["split_summary_json"] or "{}")
    payload: dict[str, Any] = {
        "id": row["id"],
        "name": row["name"],
        "purpose": row["purpose"],
        "classifier": row["classifier"],
        "classifier_display_name": _display_name(row["classifier"]),
        "dataset_id": row["dataset_id"],
        "dataset_hash": row["dataset_hash"],
        "dataset_version": int(row["dataset_version"]),
        "created_at": row["created_at"],
        "stale": stale,
        "stale_reason": row["stale_reason"],
        "train_count": int(row["train_count"]),
        "test_count": int(row["test_count"]),
        "hyperparameters": json.loads(row["hyperparams_json"]),
        "split_config": json.loads(row["split_config_json"]),
        "split_summary": split_summary,
        "feature_config": {
            "reference_resistance_ohm": feature_config.get("reference_resistance_ohm"),
            "schema_version": row["feature_schema_version"],
            "features": [{"name": name, "label": label} for name, label in zip(FEATURE_NAMES, FEATURE_LABELS, strict=True)],
        },
        "library_versions": json.loads(row["library_versions_json"]),
        "classes": [{"label": int(label), "name": class_name(int(label))} for label in (0, 1)],
        "status": "stale" if stale else "trained",
    }
    if stale:
        payload.update(
            {
                "metrics": None,
                "confusion_matrix": None,
                "per_load": [],
                "feature_importance": None,
                "tree": None,
                "analytical_summary": None,
            }
        )
        return payload
    payload.update(
        {
            "metrics": json.loads(row["metrics_json"]),
            "confusion_matrix": json.loads(row["confusion_matrix_json"]),
            "per_load": json.loads(row["per_load_json"]),
            "feature_importance": json.loads(row["feature_importance_json"]),
            "analytical_summary": row["analytical_summary"],
        }
    )
    payload["tree"] = json.loads(row["tree_json"]) if include_tree and row["tree_json"] else None
    return payload


def list_models(
    db: Database, *, dataset_id: str | None = None, purpose: str | None = None
) -> list[dict[str, Any]]:
    with db.connection() as connection:
        query = "SELECT * FROM models"
        clauses: list[str] = []
        params: list[Any] = []
        if dataset_id:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if purpose:
            clauses.append("purpose = ?")
            params.append(purpose)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC, id DESC"
        rows = connection.execute(query, params).fetchall()
        refreshed = [dict(_check_freshness(connection, row)) for row in rows]
    result: list[dict[str, Any]] = []
    for row in refreshed:
        serialized = serialize_model(row, include_tree=False)
        serialized.pop("tree", None)
        result.append(serialized)
    return result


def get_model(db: Database, model_id: str) -> dict[str, Any]:
    return serialize_model(_get_model_row(db, model_id), include_tree=True)


def _load_estimator(blob: bytes) -> Any:
    return joblib.load(io.BytesIO(blob))


def _insert_predictions(
    connection: Any,
    model_id: str,
    records: list[dict[str, Any]],
    indices: np.ndarray,
    actual: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    split: str = "test",
) -> None:
    values = []
    for position, dataset_index in enumerate(indices):
        record = records[int(dataset_index)]
        true_label = int(actual[position])
        predicted_label = int(predictions[position])
        values.append(
            (
                model_id,
                int(record["row_id"]),
                int(record["row_index"]),
                split,
                true_label,
                predicted_label,
                float(probabilities[position]),
                1 if true_label == predicted_label else 0,
            )
        )
    connection.executemany(
        """
        INSERT INTO predictions(
            model_id, row_id, row_index, split, actual_label, predicted_label,
            probability_faulty, correct
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        values,
    )


def train_model(db: Database, request: TrainingRequest) -> dict[str, Any]:
    with db.connection() as connection:
        dataset = connection.execute("SELECT * FROM datasets WHERE id = ?", (request.dataset_id,)).fetchone()
        if dataset is None:
            raise NotFoundError("Dataset not found.")
        dataset_meta = dict(dataset)
    if not bool(dataset_meta["labeled"]):
        raise ValidationAppError("Dataset is unlabeled. Import a labeled dataset to train a classifier.")

    reference = get_reference_resistance(db)
    raw_rows = fetch_dataset_rows(db, request.dataset_id)
    extraction = extract_features(raw_rows, reference)
    if extraction.valid_count == 0:
        raise ValidationAppError("Dataset contains no valid electrical measurement rows for training.")
    valid_records = extraction.valid_records
    if any(record["label"] not in (0, 1) for record in valid_records):
        raise ValidationAppError("Dataset contains valid rows without a Normal/Faulty label.")
    labels = extraction.labels
    groups = [str(record["group_id"]) for record in valid_records]
    split = grouped_stratified_split(labels, groups, request.test_percent, request.split_seed)

    matrix = extraction.matrix
    train_indices = split.train_indices
    test_indices = split.test_indices
    x_train = matrix[train_indices]
    x_test = matrix[test_indices]
    y_train = labels[train_indices]
    y_test = labels[test_indices]

    hyperparams = _hyperparameters(request)
    estimator = build_estimator(request.classifier, hyperparams)
    estimator.fit(x_train, y_train)
    predictions = np.asarray(estimator.predict(x_test), dtype=np.int64)
    probabilities = predict_probability_faulty(estimator, x_test)
    metrics, confusion = binary_metrics(y_test, predictions)
    test_loads = [float(valid_records[int(index)]["load_ohms"]) for index in test_indices]
    per_load = per_load_metrics(y_test, predictions, test_loads)
    display_name = _display_name(request.classifier)
    analytical_summary = build_analytical_summary(
        display_name, split.summary, metrics, confusion, per_load
    )

    feature_importance = [
        {
            "feature": name,
            "label": label,
            "importance": float(importance),
        }
        for name, label, importance in zip(
            FEATURE_NAMES, FEATURE_LABELS, estimator.feature_importances_, strict=True
        )
    ]
    tree_json = (
        export_decision_tree(estimator, FEATURE_LABELS)
        if request.classifier == "decision_tree"
        else None
    )

    split_summary = dict(split.summary)
    split_summary["grouping_rule"] = "explicit group_id, else seed, else simulation_run_id prefix, else row index"
    split_summary["excluded_invalid_records"] = extraction.invalid_count
    split_summary["loads_in_test"] = sorted(set(test_loads))

    buffer = io.BytesIO()
    joblib.dump(estimator, buffer)
    model_blob = buffer.getvalue()
    model_id = f"model-{uuid.uuid4().hex[:12]}"
    created_at = utc_now()
    name = f"{display_name} · {dataset_meta['name']}"
    split_config = {"test_percent": request.test_percent, "split_seed": request.split_seed}
    feature_config = {"reference_resistance_ohm": reference}

    with db.connection() as connection:
        connection.execute(
            """
            INSERT INTO models(
                id, dataset_id, dataset_hash, dataset_version, name, purpose, classifier,
                hyperparams_json, split_config_json, split_summary_json,
                feature_config_json, feature_schema_version, feature_names_json,
                metrics_json, confusion_matrix_json, per_load_json, analytical_summary,
                feature_importance_json, tree_json, model_blob, train_count, test_count,
                library_versions_json, stale, stale_reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
            """,
            (
                model_id,
                request.dataset_id,
                dataset_meta["content_hash"],
                int(dataset_meta["version"]),
                name,
                request.purpose,
                request.classifier,
                json.dumps(hyperparams),
                json.dumps(split_config),
                json.dumps(split_summary),
                json.dumps(feature_config),
                FEATURE_SCHEMA_VERSION,
                json.dumps(list(FEATURE_NAMES)),
                json.dumps(metrics),
                json.dumps(confusion),
                json.dumps(per_load),
                analytical_summary,
                json.dumps(feature_importance),
                None if tree_json is None else json.dumps(tree_json),
                model_blob,
                len(train_indices),
                len(test_indices),
                json.dumps(library_versions()),
                created_at,
            ),
        )
        _insert_predictions(
            connection,
            model_id,
            valid_records,
            test_indices,
            y_test,
            predictions,
            probabilities,
            split="test",
        )
    return get_model(db, model_id)


def get_model_predictions(db: Database, model_id: str) -> dict[str, Any]:
    row = _get_model_row(db, model_id)
    if bool(row["stale"]):
        raise ConflictError(
            row["stale_reason"] or "Model results are stale. Retrain the classifier.",
            {"model_id": model_id, "stale": True},
        )
    with db.connection() as connection:
        records = connection.execute(
            """
            SELECT p.row_index, p.actual_label, p.predicted_label, p.probability_faulty,
                   p.correct, p.split, r.simulation_run_id, r.severity, r.load_ohms
              FROM predictions p
              JOIN dataset_rows r ON r.id = p.row_id
             WHERE p.model_id = ?
             ORDER BY p.row_index
            """,
            (model_id,),
        ).fetchall()
    items: list[dict[str, Any]] = []
    actual_labels: list[int] = []
    predicted_labels: list[int] = []
    for record in records:
        actual = int(record["actual_label"])
        predicted = int(record["predicted_label"])
        actual_labels.append(actual)
        predicted_labels.append(predicted)
        probability_faulty = float(record["probability_faulty"])
        items.append(
            {
                "row_index": int(record["row_index"]),
                "simulation_run_id": record["simulation_run_id"],
                "severity": record["severity"],
                "load_ohms": float(record["load_ohms"]),
                "split": record["split"],
                "actual_label": actual,
                "actual_class": class_name(actual),
                "predicted_label": predicted,
                "predicted_class": class_name(predicted),
                "probability_faulty": probability_faulty,
                "probability_predicted": probability_faulty if predicted == 1 else 1.0 - probability_faulty,
                "correct": bool(record["correct"]),
            }
        )
    counts = prediction_counts(actual_labels, predicted_labels)
    return {
        "model_id": model_id,
        "counts": counts,
        "predictions": items,
    }


def predict_unseen(db: Database, model_id: str, records: Sequence[MeasurementRecord]) -> dict[str, Any]:
    row = _get_model_row(db, model_id)
    if bool(row["stale"]):
        raise ConflictError(
            row["stale_reason"] or "Model is stale. Retrain before generating predictions.",
            {"model_id": model_id, "stale": True},
        )
    if not records:
        raise ValidationAppError("At least one measurement record is required for prediction.")
    feature_config = json.loads(row["feature_config_json"] or "{}")
    try:
        reference = float(feature_config["reference_resistance_ohm"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationAppError("Stored model feature configuration is invalid; retrain the model.") from exc
    feature_rows: list[dict[str, float]] = []
    for index, record in enumerate(records):
        try:
            feature_rows.append(
                compute_electrical_features(
                    record.contact_voltage_v, record.current_a, record.load_ohms, reference
                )
            )
        except ValueError as exc:
            raise ValidationAppError(f"Record {index + 1}: {exc}") from exc
    frame = pd.DataFrame(feature_rows, columns=list(FEATURE_NAMES), dtype="float64")
    matrix = frame.to_numpy(dtype=np.float64)
    estimator = _load_estimator(row["model_blob"])
    predictions = np.asarray(estimator.predict(matrix), dtype=np.int64)
    probabilities = predict_probability_faulty(estimator, matrix)
    results: list[dict[str, Any]] = []
    for index, (record, predicted, probability) in enumerate(zip(records, predictions, probabilities, strict=True)):
        predicted_label = int(predicted)
        probability_faulty = float(probability)
        results.append(
            {
                "index": index,
                "record_id": record.record_id or f"record-{index + 1}",
                "input": {
                    "load_ohms": record.load_ohms,
                    "contact_voltage_v": record.contact_voltage_v,
                    "current_a": record.current_a,
                },
                "features": feature_rows[index],
                "predicted_label": predicted_label,
                "predicted_class": class_name(predicted_label),
                "probability_faulty": probability_faulty,
                "probability_predicted": probability_faulty if predicted_label == 1 else 1.0 - probability_faulty,
            }
        )
    normal_count = sum(1 for result in results if result["predicted_label"] == 0)
    return {
        "model_id": model_id,
        "model_name": row["name"],
        "reference_resistance_ohm": reference,
        "count": len(results),
        "counts": {"Normal": normal_count, "Faulty / Loose": len(results) - normal_count},
        "predictions": results,
    }


def predict_csv_text(db: Database, model_id: str, text: str) -> dict[str, Any]:
    rows, _ = parse_csv_text(text)
    records = [
        MeasurementRecord(
            record_id=row["simulation_run_id"],
            load_ohms=row["load_ohms"],
            contact_voltage_v=row["contact_voltage_v"],
            current_a=row["current_a"],
        )
        for row in rows
    ]
    return predict_unseen(db, model_id, records)


def stale_model_info(row: Mapping[str, Any]) -> dict[str, Any]:
    return serialize_model(row, include_tree=False)
