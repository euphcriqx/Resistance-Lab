"""Real Scikit-learn estimator training, tree export, and metric consistency."""
from __future__ import annotations

import io
import json

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from backend.config import FEATURE_LABELS, FEATURE_NAMES
from backend.services.models import export_decision_tree, library_versions, predict_probability_faulty
from tests.conftest import import_fixture_dataset, simulation_rows


def _stored_estimator(client, model_id: str):
    with client.app.state.db.connection() as connection:
        row = connection.execute("SELECT model_blob FROM models WHERE id = ?", (model_id,)).fetchone()
    assert row is not None
    return joblib.load(io.BytesIO(row["model_blob"]))


def test_decision_tree_training_uses_real_sklearn_estimator_and_matches_stored_results(client):
    dataset = import_fixture_dataset(client, simulation_rows(10), "Tree consistency")
    response = client.post(
        "/api/models",
        json={"dataset_id": dataset["id"], "classifier": "decision_tree", "test_percent": 25, "split_seed": 42},
    )
    assert response.status_code == 201, response.text
    model = response.json()
    assert model["classifier"] == "decision_tree"
    assert model["classifier_display_name"] == "Decision Tree"
    assert model["purpose"] == "detection"

    estimator = _stored_estimator(client, model["id"])
    assert isinstance(estimator, DecisionTreeClassifier)
    assert estimator.criterion == "gini"
    assert estimator.max_depth == 5
    assert estimator.random_state == 42
    assert estimator.classes_.tolist() == [0, 1]

    predictions_response = client.get(f"/api/models/{model['id']}/predictions")
    assert predictions_response.status_code == 200
    predictions = predictions_response.json()["predictions"]
    assert len(predictions) == model["test_count"]

    row_indices = [item["row_index"] for item in predictions]
    detail = client.get(f"/api/datasets/{dataset['id']}?limit=5000").json()
    rows_by_index = {row["row_index"]: row for row in detail["rows"]}
    test_rows = [rows_by_index[index] for index in row_indices]
    reference = model["feature_config"]["reference_resistance_ohm"]
    feature_rows = []
    for row in test_rows:
        voltage = row["contact_voltage_v"]
        current = row["current_a"]
        load = row["load_ohms"]
        estimated = voltage / current
        feature_rows.append(
            [
                voltage,
                current,
                estimated,
                load,
                estimated / load,
                estimated / reference,
                current * current * estimated,
            ]
        )
    x_test = np.asarray(feature_rows, dtype=np.float64)
    y_true = np.asarray([row["label"] for row in test_rows], dtype=np.int64)

    # Real estimator predictions reproduce the stored per-record predictions and probabilities.
    expected_pred = estimator.predict(x_test)
    expected_prob = predict_probability_faulty(estimator, x_test)
    np.testing.assert_array_equal(
        [item["predicted_label"] for item in predictions], expected_pred.tolist()
    )
    np.testing.assert_allclose(
        [item["probability_faulty"] for item in predictions], expected_prob, rtol=0, atol=1e-12
    )

    # Metrics equal independent Scikit-learn metric calculations on those held-out predictions.
    expected_cm = confusion_matrix(y_true, expected_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in expected_cm.ravel())
    assert model["confusion_matrix"] == {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    assert model["metrics"]["accuracy"] == pytest.approx(accuracy_score(y_true, expected_pred))
    assert model["metrics"]["precision"] == pytest.approx(
        precision_score(y_true, expected_pred, pos_label=1, zero_division=0)
    )
    assert model["metrics"]["recall"] == pytest.approx(
        recall_score(y_true, expected_pred, pos_label=1, zero_division=0)
    )
    assert model["metrics"]["f1"] == pytest.approx(
        f1_score(y_true, expected_pred, pos_label=1, zero_division=0)
    )
    assert model["metrics"]["support"] == model["test_count"]

    # Stored feature importances are the estimator's impurity-based values.
    np.testing.assert_allclose(
        [item["importance"] for item in model["feature_importance"]],
        estimator.feature_importances_,
        rtol=0,
        atol=1e-15,
    )
    assert [item["feature"] for item in model["feature_importance"]] == list(FEATURE_NAMES)
    assert [item["label"] for item in model["feature_importance"]] == list(FEATURE_LABELS)
    assert sum(item["importance"] for item in model["feature_importance"]) == pytest.approx(1.0)

    # Tree JSON mirrors the fitted sklearn tree structure and class counts.
    tree = model["tree"]
    assert tree["node_count"] == estimator.tree_.node_count
    assert tree["max_depth"] == estimator.tree_.max_depth
    assert tree["leaf_count"] == estimator.get_n_leaves()
    assert tree["root"]["samples"] == model["train_count"]
    assert tree["root"]["counts"] == [
        model["split_summary"]["train_class_distribution"]["Normal"],
        model["split_summary"]["train_class_distribution"]["Faulty / Loose"],
    ]
    assert tree["root"]["counts"][0] + tree["root"]["counts"][1] == model["train_count"]

    visited: dict[int, dict] = {}

    def walk(node):
        assert node["id"] not in visited
        visited[node["id"]] = node
        if node["left"] is None:
            assert node["right"] is None
            assert node["feature"] is None and node["threshold"] is None
            assert node["predicted_class"] == int(np.argmax(node["counts"]))
            assert node["predicted_label"] == ("Normal" if node["predicted_class"] == 0 else "Faulty / Loose")
        else:
            assert node["right"] is not None
            assert node["feature"] in FEATURE_NAMES
            assert node["feature_label"] in FEATURE_LABELS
            assert node["threshold"] is not None
            child_counts = [
                node["left"]["counts"][i] + node["right"]["counts"][i] for i in range(2)
            ]
            assert child_counts == node["counts"]
            assert node["left"]["samples"] + node["right"]["samples"] == node["samples"]
            walk(node["left"])
            walk(node["right"])

    walk(tree["root"])
    assert len(visited) == tree["node_count"]


def test_random_forest_training_uses_real_estimator(client):
    dataset = import_fixture_dataset(client, simulation_rows(10), "Forest consistency")
    response = client.post(
        "/api/models",
        json={
            "dataset_id": dataset["id"],
            "classifier": "random_forest",
            "purpose": "detection",
            "test_percent": 25,
            "split_seed": 11,
            "n_estimators": 24,
            "max_depth": 4,
        },
    )
    assert response.status_code == 201, response.text
    model = response.json()
    assert model["classifier"] == "random_forest"
    assert model["classifier_display_name"] == "Random Forest"
    assert model["tree"] is None
    assert model["hyperparameters"]["n_estimators"] == 24
    estimator = _stored_estimator(client, model["id"])
    assert isinstance(estimator, RandomForestClassifier)
    assert len(estimator.estimators_) == 24
    assert estimator.random_state == 11
    assert sum(item["importance"] for item in model["feature_importance"]) == pytest.approx(1.0)
    predictions = client.get(f"/api/models/{model['id']}/predictions").json()
    assert len(predictions["predictions"]) == model["test_count"]
    unseen = client.post(
        f"/api/models/{model['id']}/predict",
        json={"records": [{"load_ohms": 12, "contact_voltage_v": 0.5, "current_a": 0.95}]},
    )
    assert unseen.status_code == 200


def test_decision_tree_hyperparameters_are_applied(client):
    dataset = import_fixture_dataset(client, simulation_rows(10), "Pilot hyperparameters")
    response = client.post(
        "/api/models",
        json={
            "dataset_id": dataset["id"],
            "classifier": "decision_tree",
            "purpose": "pilot",
            "test_percent": 30,
            "split_seed": 5,
            "criterion": "entropy",
            "max_depth": 3,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "ccp_alpha": 0.0,
            "min_impurity_decrease": 0.0,
        },
    )
    assert response.status_code == 201, response.text
    model = response.json()
    assert model["purpose"] == "pilot"
    assert model["hyperparameters"]["criterion"] == "entropy"
    assert model["hyperparameters"]["max_depth"] == 3
    assert model["hyperparameters"]["min_samples_split"] == 4
    assert model["hyperparameters"]["min_samples_leaf"] == 2
    assert model["hyperparameters"]["max_features"] == "sqrt"
    assert model["hyperparameters"]["class_weight"] == "balanced"
    estimator = _stored_estimator(client, model["id"])
    assert estimator.criterion == "entropy"
    assert estimator.max_depth == 3
    assert estimator.min_samples_split == 4
    assert estimator.min_samples_leaf == 2
    assert estimator.max_features == "sqrt"
    assert estimator.class_weight == "balanced"
    assert model["tree"]["max_depth"] <= 3
    assert model["tree"]["class_weighted"] is True
    assert model["tree"]["root"]["samples"] == model["train_count"]
    assert sum(model["tree"]["root"]["counts"]) == model["train_count"]
    assert model["tree"]["root"]["counts"] == [
        pytest.approx(model["train_count"] / 2, abs=1),
        pytest.approx(model["train_count"] / 2, abs=1),
    ]
    assert model["split_summary"]["requested_test_percent"] == 30.0
    assert model["split_summary"]["random_seed"] == 5


def test_export_decision_tree_handles_class_weighted_counts_and_predictions():
    # With balanced weights the minority class gets a higher per-sample weight,
    # so a leaf can be predicted Faulty even when raw Normal samples are more numerous.
    x = np.array([[0.0]] * 10 + [[1.0]] * 4 + [[10.0]] * 8)
    y = np.array([0] * 10 + [1] * 4 + [0] * 8)
    estimator = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=0).fit(x, y)
    exported = export_decision_tree(estimator, ["Only feature"])
    assert exported["class_weighted"] is True
    root = exported["root"]
    assert root["samples"] == 22
    assert root["counts"] == [11, 11]
    assert root["left"] is not None and root["right"] is not None
    for child in (root["left"], root["right"]):
        assert child["samples"] == sum(child["counts"])
    mixed_leaf = root["right"]
    # Raw counts on this leaf are 8 Normal vs 4 Faulty, but sklearn predicts Faulty.
    np.testing.assert_array_equal(estimator.predict(np.array([[1.0], [10.0]])), [1, 1])
    assert mixed_leaf["predicted_class"] == 1
    assert mixed_leaf["predicted_label"] == "Faulty / Loose"
    assert mixed_leaf["counts"][1] > mixed_leaf["counts"][0]
    assert sum(node["samples"] for node in (root["left"], root["right"])) == root["samples"]
    json.dumps(exported)


def test_export_decision_tree_unweighted_is_not_flagged_class_weighted():
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    estimator = DecisionTreeClassifier(max_depth=1, random_state=0).fit(x, y)
    exported = export_decision_tree(estimator, ["Only feature"])
    assert exported["class_weighted"] is False


def test_export_decision_tree_handles_small_hand_fitted_tree():
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    estimator = DecisionTreeClassifier(max_depth=1, random_state=0).fit(x, y)
    exported = export_decision_tree(estimator, ["Only feature"])
    assert exported["node_count"] == 3
    assert exported["leaf_count"] == 2
    assert exported["max_depth"] == 1
    root = exported["root"]
    assert root["feature"] == "contact_voltage_v"
    assert root["feature_label"] == "Only feature"
    assert root["counts"] == [2, 2]
    assert root["left"]["counts"] == [2, 0]
    assert root["right"]["counts"] == [0, 2]
    assert root["left"]["predicted_label"] == "Normal"
    assert root["right"]["predicted_label"] == "Faulty / Loose"
    json.dumps(exported)


def test_predict_probability_handles_single_class_estimator():
    estimator = DecisionTreeClassifier(random_state=0).fit(np.array([[0.0], [1.0]]), np.array([1, 1]))
    probability = predict_probability_faulty(estimator, np.array([[0.5], [2.0]]))
    np.testing.assert_allclose(probability, [1.0, 1.0])


def test_library_versions_are_recorded():
    versions = library_versions()
    assert set(versions) == {"python", "scikit-learn", "pandas", "numpy", "joblib"}
    assert all(isinstance(value, str) and value for value in versions.values())
