"""API integration tests across datasets, analysis, training, evaluation, and prediction."""
from __future__ import annotations

import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.tree import DecisionTreeClassifier

from backend.config import FEATURE_NAMES
from backend.main import create_app
from tests.conftest import import_fixture_dataset, rows_to_csv, simulation_rows


def _train(client: TestClient, dataset_id: str, **overrides):
    payload = {
        "dataset_id": dataset_id,
        "classifier": "decision_tree",
        "purpose": "detection",
        "test_percent": 25,
        "split_seed": 42,
    }
    payload.update(overrides)
    response = client.post("/api/models", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


def test_health_and_settings(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["feature_schema_version"] == "electrical-v1"
    assert body["reference_resistance_ohm"] == 0.05
    assert body["active_dataset_id"] is None
    assert isinstance(body["ngspice_available"], bool)
    for name in ("python", "sqlite", "fastapi", "scikit-learn", "pandas", "numpy", "joblib"):
        assert body["versions"][name]

    settings = client.get("/api/settings")
    assert settings.status_code == 200
    assert settings.json() == {
        "reference_resistance_ohm": 0.05,
        "active_dataset_id": None,
        "feature_schema_version": "electrical-v1",
    }


def test_import_validation_and_dataset_inspection(client):
    empty = client.post("/api/datasets/import", files={"file": ("empty.csv", "", "text/csv")})
    assert empty.status_code == 422
    assert "empty" in empty.json()["detail"].lower()

    missing = client.post(
        "/api/datasets/import",
        files={"file": ("missing.csv", "load_ohms,contact_voltage_v\n12,1.0\n", "text/csv")},
    )
    assert missing.status_code == 422
    assert "current_a" in missing.json()["detail"]

    bad_values = [
        ("load", "load_ohms,contact_voltage_v,current_a,severity\n0,1.0,0.5,Normal\n"),
        ("voltage", "load_ohms,contact_voltage_v,current_a,severity\n12,-0.1,0.5,Normal\n"),
        ("current", "load_ohms,contact_voltage_v,current_a,severity\n12,1.0,0,Normal\n"),
        ("numeric", "load_ohms,contact_voltage_v,current_a,severity\n12,abc,0.5,Normal\n"),
        ("severity", "load_ohms,contact_voltage_v,current_a,severity\n12,1.0,0.5,Unknown\n"),
        ("conflict", "load_ohms,contact_voltage_v,current_a,severity,label\n12,1.0,0.5,Normal,1\n"),
        ("blank-label", "load_ohms,contact_voltage_v,current_a,severity,label\n12,1.0,0.5,,\n"),
        ("inf", "load_ohms,contact_voltage_v,current_a,severity\n12,inf,0.5,Normal\n"),
    ]
    for label, text in bad_values:
        response = client.post(
            "/api/datasets/import", files={"file": (f"{label}.csv", text, "text/csv")}
        )
        assert response.status_code == 422, (label, response.text)
    assert client.get("/api/datasets").json()["datasets"] == []

    rows = simulation_rows(3)
    dataset = import_fixture_dataset(client, rows, "Validated fixture")
    assert dataset["name"] == "Validated fixture"
    assert dataset["row_count"] == len(rows)
    assert dataset["labeled"] is True
    assert dataset["version"] == 1
    assert dataset["active"] is True
    assert dataset["class_distribution"] == {"Normal": 15, "Faulty / Loose": 45}
    assert len(dataset["content_hash"]) == 64
    assert "rows" not in dataset

    listing = client.get("/api/datasets").json()
    assert listing["active_dataset_id"] == dataset["id"]
    assert len(listing["datasets"]) == 1

    detail = client.get(f"/api/datasets/{dataset['id']}?limit=2")
    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["returned_rows"] == 2
    assert [row["row_index"] for row in detail_body["rows"]] == [0, 1]
    assert detail_body["rows"][0]["simulation_run_id"].startswith("S001-")

    second = import_fixture_dataset(client, simulation_rows(3), "Second fixture")
    assert second["active"] is True
    activated = client.post(f"/api/datasets/{dataset['id']}/activate")
    assert activated.status_code == 200
    assert activated.json()["active"] is True
    assert client.get("/api/settings").json()["active_dataset_id"] == dataset["id"]
    assert client.get("/api/datasets/does-not-exist").status_code == 404
    assert client.post("/api/datasets/does-not-exist/activate").status_code == 404


def test_legacy_camelcase_csv_aliases_are_accepted(client):
    csv_text = (
        "run_id,seed,severity,load,actualR,contactV,current,idealV,idealI,voltageNoise,currentNoise\n"
        "run-a,3,Normal,12,0.05,0.6,0.995,0.6,0.995,2,2\n"
        "run-a,3,Severe loose,12,0.5,5.0,0.96,5.0,0.96,2,2\n"
        "run-b,4,Normal,9,0.04,0.48,1.33,0.48,1.33,1,1\n"
        "run-b,4,Severe loose,9,0.5,5.68,1.263,5.68,1.263,1,1\n"
    )
    response = client.post(
        "/api/datasets/import",
        files={"file": ("legacy.csv", csv_text, "text/csv")},
        data={"name": "Legacy camelCase"},
    )
    assert response.status_code == 201, response.text
    dataset = response.json()
    assert dataset["row_count"] == 4
    assert dataset["class_distribution"] == {"Normal": 2, "Faulty / Loose": 2}
    detail = client.get(f"/api/datasets/{dataset['id']}?limit=10").json()
    assert detail["rows"][0]["group_id"] == "seed:3"
    assert detail["rows"][0]["contact_voltage_v"] == 0.6
    assert detail["rows"][0]["load_ohms"] == 12.0
    assert detail["rows"][0]["severity"] == "Normal"


def test_unlabeled_import_and_analysis_with_invalid_stored_row(client):
    unlabeled_csv = "simulation_run_id,load_ohms,contact_voltage_v,current_a\nU1,12,0.4,1.0\nU2,9,0.5,1.0\n"
    response = client.post(
        "/api/datasets/import", files={"file": ("unlabeled.csv", unlabeled_csv, "text/csv")}
    )
    assert response.status_code == 201
    dataset = response.json()
    assert dataset["labeled"] is False
    assert dataset["class_distribution"] == {"Normal": 0, "Faulty / Loose": 0}
    training = client.post("/api/models", json={"dataset_id": dataset["id"]})
    assert training.status_code == 422
    assert "unlabeled" in training.json()["detail"].lower()

    # Inject a physically invalid row directly into SQLite to verify the analysis layer
    # excludes invalid measurements rather than trusting persisted data blindly.
    with client.app.state.db.connection() as connection:
        connection.execute(
            """
            INSERT INTO dataset_rows(
                dataset_id, row_index, simulation_run_id, group_id, seed, severity, label,
                load_ohms, contact_resistance_ohms, contact_voltage_v, current_a,
                ideal_contact_voltage_v, ideal_current_a, voltage_noise_mv, current_noise_ma
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset["id"],
                2,
                "bad-row-1",
                "row:2",
                None,
                None,
                None,
                12.0,
                None,
                -1.0,
                1.0,
                None,
                None,
                None,
                None,
            ),
        )
    analysis = client.get(f"/api/datasets/{dataset['id']}/analysis")
    assert analysis.status_code == 200
    body = analysis.json()
    assert body["summary"]["total_records"] == 3
    assert body["summary"]["valid_records"] == 2
    assert body["summary"]["invalid_records"] == 1
    assert body["summary"]["invalid_reasons"] == {"Contact voltage drop must be nonnegative.": 1}

    features = client.get(f"/api/datasets/{dataset['id']}/features?limit=10")
    assert features.status_code == 200
    preview = features.json()
    assert preview["total_records"] == 3
    assert preview["valid_records"] == 2
    assert preview["invalid_records"] == 1
    assert preview["class_distribution"] == {"Normal": 0, "Faulty / Loose": 0, "unlabeled": 2}
    assert preview["features"] == [
        {"name": "contact_voltage_v", "label": "Contact voltage drop (V)"},
        {"name": "current_a", "label": "Current (A)"},
        {"name": "estimated_contact_resistance_ohm", "label": "Estimated contact resistance (Ω)"},
        {"name": "load_ohms", "label": "Load resistance (Ω)"},
        {"name": "load_normalized_resistance", "label": "Load-normalized resistance (Ω/Ω)"},
        {"name": "resistance_ratio", "label": "Resistance ratio (Ω/Ω)"},
        {"name": "contact_power_w", "label": "Contact power dissipation (W)"},
    ]
    assert all(row["valid"] for row in preview["preview"])
    assert preview["preview"][0]["features"]["estimated_contact_resistance_ohm"] == pytest.approx(0.4)
    assert preview["preview"][0]["actual_class"] is None


def test_analysis_equations_chart_aggregation_and_export_roundtrip(client):
    rows = simulation_rows(4)
    dataset = import_fixture_dataset(client, rows, "Analysis fixture")
    analysis_response = client.get(f"/api/datasets/{dataset['id']}/analysis")
    assert analysis_response.status_code == 200
    analysis = analysis_response.json()
    assert analysis["summary"] == {
        "total_records": 80,
        "valid_records": 80,
        "invalid_records": 0,
        "invalid_reasons": {},
    }
    assert analysis["reference_resistance_ohm"] == 0.05
    assert analysis["severities"] == [
        "Normal",
        "Early loose",
        "Moderate loose",
        "Severe loose",
    ]
    assert len(analysis["derived_rows"]) == 80
    assert analysis["derived_total"] == 80

    first = analysis["derived_rows"][0]
    source = rows[0]
    estimated = source["contact_voltage_v"] / source["current_a"]
    assert first["estimated_contact_resistance_ohm"] == pytest.approx(estimated, rel=1e-14)
    assert first["load_normalized_resistance"] == pytest.approx(estimated / source["load_ohms"])
    assert first["resistance_ratio"] == pytest.approx(estimated / 0.05)
    assert first["contact_power_w"] == pytest.approx(
        source["current_a"] ** 2 * estimated, rel=1e-14
    )

    total_points = 5 * 4
    assert len(analysis["chart_rows"]) == total_points
    chart_index = {(row["load_ohms"], row["severity"]): row for row in analysis["chart_rows"]}
    for load in (6, 9, 12, 18, 24):
        for severity in ("Normal", "Early loose", "Moderate loose", "Severe loose"):
            subset = [
                row
                for row in rows
                if row["load_ohms"] == load and row["severity"] == severity
            ]
            point = chart_index[(load, severity)]
            assert point["records"] == 4
            assert point["mean_contact_voltage_v"] == pytest.approx(
                sum(r["contact_voltage_v"] for r in subset) / 4
            )
            assert point["mean_current_a"] == pytest.approx(
                sum(r["current_a"] for r in subset) / 4
            )
            assert point["mean_estimated_contact_resistance_ohm"] == pytest.approx(
                sum(r["contact_voltage_v"] / r["current_a"] for r in subset) / 4
            )

    export = client.get(f"/api/datasets/{dataset['id']}/export")
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("text/csv")
    assert "attachment" in export.headers["content-disposition"]
    exported_csv = export.text
    header = exported_csv.splitlines()[0].split(",")
    assert header == [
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
    exported_frame = pd.read_csv(io.StringIO(exported_csv))
    assert len(exported_frame) == 80
    assert exported_frame.loc[0, "estimated_contact_resistance_ohm"] == pytest.approx(estimated)
    assert exported_frame.loc[0, "contact_power_w"] == pytest.approx(
        source["current_a"] ** 2 * estimated
    )

    reimport = client.post(
        "/api/datasets/import",
        files={"file": ("roundtrip.csv", exported_csv, "text/csv")},
        data={"name": "Re-imported export"},
    )
    assert reimport.status_code == 201, reimport.text
    roundtrip = reimport.json()
    assert roundtrip["row_count"] == 80
    assert roundtrip["labeled"] is True
    assert roundtrip["class_distribution"] == dataset["class_distribution"]
    roundtrip_detail = client.get(f"/api/datasets/{roundtrip['id']}?limit=100").json()
    assert roundtrip_detail["rows"][0]["contact_voltage_v"] == pytest.approx(
        source["contact_voltage_v"]
    )
    assert roundtrip_detail["rows"][0]["contact_resistance_ohms"] == pytest.approx(
        source["contact_resistance_ohms"]
    )
    assert roundtrip_detail["rows"][0]["label"] == 0
    assert len(roundtrip_detail["rows"]) == 80


def test_training_evaluation_predictions_and_persistence(client, tmp_path):
    rows = simulation_rows(10)
    dataset = import_fixture_dataset(client, rows, "Training fixture")
    assert dataset["row_count"] == 200
    model = _train(client, dataset["id"])
    assert model["stale"] is False
    assert model["stale_reason"] is None
    assert model["name"] == "Decision Tree · Training fixture"
    assert model["train_count"] + model["test_count"] == 200
    assert model["train_count"] == model["split_summary"]["train_records"]
    assert model["test_count"] == model["split_summary"]["test_records"]
    assert model["test_count"] == model["metrics"]["support"]

    split = model["split_summary"]
    assert split["strategy"] == "StratifiedGroupKFold (Scikit-learn)"
    assert split["random_seed"] == 42
    assert split["requested_test_percent"] == 25.0
    assert split["actual_test_percent"] == pytest.approx(model["test_count"] / 200 * 100)
    assert split["total_groups"] == 10
    assert split["train_groups"] + split["test_groups"] == 10
    assert split["group_overlap_count"] == 0
    assert split["total_groups"] - split["group_overlap_count"] == split["train_groups"] + split["test_groups"]
    assert split["train_class_distribution"]["Normal"] > 0
    assert split["train_class_distribution"]["Faulty / Loose"] > 0
    assert split["test_class_distribution"]["Normal"] > 0
    assert split["test_class_distribution"]["Faulty / Loose"] > 0
    assert split["excluded_invalid_records"] == 0
    assert split["loads_in_test"]
    assert all(load in (6, 9, 12, 18, 24) for load in split["loads_in_test"])
    assert model["split_config"] == {"test_percent": 25.0, "split_seed": 42}
    assert model["feature_config"]["schema_version"] == "electrical-v1"
    assert model["feature_config"]["reference_resistance_ohm"] == 0.05

    predictions_response = client.get(f"/api/models/{model['id']}/predictions")
    assert predictions_response.status_code == 200
    predictions_body = predictions_response.json()
    predictions = predictions_body["predictions"]
    assert len(predictions) == model["test_count"]
    cm = model["confusion_matrix"]
    counts = predictions_body["counts"]
    assert counts["total"] == model["test_count"]
    assert counts["actual_normal"] == cm["tn"] + cm["fp"]
    assert counts["actual_faulty"] == cm["fn"] + cm["tp"]
    assert counts["predicted_normal"] == cm["tn"] + cm["fn"]
    assert counts["predicted_faulty"] == cm["fp"] + cm["tp"]
    assert counts["correct"] == cm["tn"] + cm["tp"]
    assert {item["split"] for item in predictions} == {"test"}
    assert all(item["split"] == "test" for item in predictions)
    # Each test group in this fixture is a seed; test rows cover exactly test_groups seeds.
    predicted_seeds = {
        next(row["seed"] for row in rows if row["simulation_run_id"] == item["simulation_run_id"])
        for item in predictions
    }
    assert len(predicted_seeds) == split["test_groups"]
    for item in predictions:
        assert 0.0 <= item["probability_faulty"] <= 1.0
        assert item["actual_class"] == ("Normal" if item["actual_label"] == 0 else "Faulty / Loose")
        if item["predicted_label"] == 1:
            assert item["probability_predicted"] == pytest.approx(item["probability_faulty"])
        else:
            assert item["probability_predicted"] == pytest.approx(1.0 - item["probability_faulty"])
        assert item["correct"] is (item["actual_label"] == item["predicted_label"])

    # Per-load rows must reconcile with the overall confusion matrix.
    per_load = model["per_load"]
    assert [row["load_ohms"] for row in per_load] == sorted(row["load_ohms"] for row in per_load)
    assert sum(row["records"] for row in per_load) == model["test_count"]
    assert sum(row["confusion_matrix"]["tp"] for row in per_load) == cm["tp"]
    assert sum(row["confusion_matrix"]["tn"] for row in per_load) == cm["tn"]
    assert sum(row["confusion_matrix"]["fp"] for row in per_load) == cm["fp"]
    assert sum(row["confusion_matrix"]["fn"] for row in per_load) == cm["fn"]
    for row in per_load:
        assert row["accuracy"] == pytest.approx(row["correct"] / row["records"])
        assert row["actual_normal"] + row["actual_faulty"] == row["records"]
        assert row["predicted_normal"] + row["predicted_faulty"] == row["records"]

    summary = model["analytical_summary"]
    assert f"{model['test_count']} independent held-out records" in summary
    assert f"{model['train_count']} training records" in summary
    assert "simulated experiment only" in summary
    assert "not a validated field-deployment measure" in summary
    assert model["library_versions"]["scikit-learn"]
    assert isinstance(model["tree"]["root"], dict)
    assert model["tree"]["root"]["id"] == 0

    # Registry and detail endpoints return the persisted model.
    detail = client.get(f"/api/models/{model['id']}").json()
    assert detail["metrics"] == model["metrics"]
    assert detail["confusion_matrix"] == model["confusion_matrix"]
    listing = client.get(f"/api/models?dataset_id={dataset['id']}&purpose=detection").json()
    assert [item["id"] for item in listing["models"]] == [model["id"]]
    assert "tree" not in listing["models"][0]
    assert client.get("/api/models?purpose=invalid").status_code == 422
    assert client.get("/api/models/model-missing").status_code == 404
    assert client.get("/api/models/model-missing/predictions").status_code == 404

    # Save the database and reopen with a fresh application instance.
    db_path = tmp_path / "resistance-test.db"
    with client.app.state.db.connection() as connection:
        stored_blob = connection.execute(
            "SELECT model_blob FROM models WHERE id = ?", (model["id"],)
        ).fetchone()["model_blob"]
    estimator = joblib.load(io.BytesIO(stored_blob))
    assert isinstance(estimator, DecisionTreeClassifier)

    app2 = create_app(db_path)
    with TestClient(app2) as client2:
        persisted = client2.get(f"/api/models/{model['id']}")
        assert persisted.status_code == 200
        assert persisted.json()["metrics"] == model["metrics"]
        assert persisted.json()["tree"]["node_count"] == model["tree"]["node_count"]
        prediction_after_restart = client2.post(
            f"/api/models/{model['id']}/predict",
            json={"records": [{"record_id": "restart", "load_ohms": 12, "contact_voltage_v": 0.6, "current_a": 0.95}]},
        )
        assert prediction_after_restart.status_code == 200
        assert prediction_after_restart.json()["count"] == 1


def test_validation_and_errors_for_training_requests(client):
    rows = simulation_rows(10)
    dataset = import_fixture_dataset(client, rows, "Validation fixture")
    invalid_payloads = [
        {"dataset_id": dataset["id"], "test_percent": 9},
        {"dataset_id": dataset["id"], "test_percent": 51},
        {"dataset_id": dataset["id"], "split_seed": -1},
        {"dataset_id": dataset["id"], "classifier": "svm"},
        {"dataset_id": dataset["id"], "purpose": "other"},
        {"dataset_id": dataset["id"], "criterion": "absolute_error"},
        {"dataset_id": dataset["id"], "max_depth": 0},
        {"dataset_id": dataset["id"], "min_samples_split": 1},
        {"dataset_id": dataset["id"], "min_samples_leaf": 0},
        {"dataset_id": dataset["id"], "max_features": "auto"},
        {"dataset_id": dataset["id"], "ccp_alpha": -0.1},
        {"dataset_id": dataset["id"], "ccp_alpha": 1.5},
        {"dataset_id": dataset["id"], "min_impurity_decrease": -0.1},
        {"dataset_id": dataset["id"], "n_estimators": 5},
        {"dataset_id": dataset["id"], "unexpected": True},
    ]
    for payload in invalid_payloads:
        response = client.post("/api/models", json=payload)
        assert response.status_code == 422, (payload, response.text)
    assert client.post("/api/models", json={"dataset_id": "missing"}).status_code == 404

    # A single-group dataset cannot be split without leakage.
    one_group = simulation_rows(2)
    for row in one_group:
        row["seed"] = 0
        row["simulation_run_id"] = f"same-{row['severity']}-{row['load_ohms']}"
    one_group_csv = rows_to_csv(one_group)
    # Only two seeds exist; force all rows to one explicit group through the seed column.
    one_group_response = client.post(
        "/api/datasets/import",
        files={"file": ("one-group.csv", one_group_csv, "text/csv")},
        data={"name": "One group"},
    )
    assert one_group_response.status_code == 201
    single = client.post("/api/models", json={"dataset_id": one_group_response.json()["id"]})
    assert single.status_code == 422
    assert "two independent groups" in single.json()["detail"].lower()

    # A one-class dataset cannot train a binary classifier.
    normal_rows = [row for row in rows if row["severity"] == "Normal"]
    normal_csv = rows_to_csv(normal_rows)
    normal_response = client.post(
        "/api/datasets/import",
        files={"file": ("normal-only.csv", normal_csv, "text/csv")},
        data={"name": "Normal only"},
    )
    assert normal_response.status_code == 201
    single_class = client.post("/api/models", json={"dataset_id": normal_response.json()["id"]})
    assert single_class.status_code == 422
    assert "both normal" in single_class.json()["detail"].lower()


def test_unseen_json_and_csv_prediction(client):
    rows = simulation_rows(10)
    dataset = import_fixture_dataset(client, rows, "Prediction fixture")
    model = _train(client, dataset["id"])
    model_id = model["id"]

    response = client.post(
        f"/api/models/{model_id}/predict",
        json={
            "records": [
                {"record_id": "manual-1", "load_ohms": 12.0, "contact_voltage_v": 1.2, "current_a": 0.8},
                {"load_ohms": 24.0, "contact_voltage_v": 0.0, "current_a": 1.0},
            ]
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 2
    assert body["model_id"] == model_id
    assert body["model_name"] == model["name"]
    assert body["reference_resistance_ohm"] == 0.05
    assert body["counts"]["Normal"] + body["counts"]["Faulty / Loose"] == 2
    first = body["predictions"][0]
    assert first["record_id"] == "manual-1"
    assert first["input"] == {"load_ohms": 12.0, "contact_voltage_v": 1.2, "current_a": 0.8}
    assert first["features"] == {
        "contact_voltage_v": 1.2,
        "current_a": 0.8,
        "estimated_contact_resistance_ohm": pytest.approx(1.5, rel=0, abs=1e-14),
        "load_ohms": 12.0,
        "load_normalized_resistance": pytest.approx(0.125, rel=0, abs=1e-14),
        "resistance_ratio": pytest.approx(30.0, rel=0, abs=1e-14),
        "contact_power_w": pytest.approx(0.96, rel=0, abs=1e-14),
    }
    assert first["predicted_label"] in (0, 1)
    assert first["predicted_class"] == ("Normal" if first["predicted_label"] == 0 else "Faulty / Loose")
    assert 0.0 <= first["probability_faulty"] <= 1.0
    assert first["probability_predicted"] == pytest.approx(
        first["probability_faulty"]
        if first["predicted_label"] == 1
        else 1.0 - first["probability_faulty"]
    )
    assert body["predictions"][1]["record_id"] == "record-2"

    # Ground-truth or severity fields are forbidden model inputs.
    rejection = client.post(
        f"/api/models/{model_id}/predict",
        json={
            "records": [
                {
                    "load_ohms": 12,
                    "contact_voltage_v": 0.6,
                    "current_a": 0.95,
                    "contact_resistance_ohms": 0.9,
                }
            ]
        },
    )
    assert rejection.status_code == 422
    severity_rejection = client.post(
        f"/api/models/{model_id}/predict",
        json={"records": [{"load_ohms": 12, "contact_voltage_v": 0.6, "current_a": 0.95, "severity": "Normal"}]},
    )
    assert severity_rejection.status_code == 422
    for bad in (
        [],
        [{"load_ohms": 0, "contact_voltage_v": 0.6, "current_a": 0.95}],
        [{"load_ohms": 12, "contact_voltage_v": -0.1, "current_a": 0.95}],
        [{"load_ohms": 12, "contact_voltage_v": 0.6, "current_a": 0}],
        [{"load_ohms": 12, "contact_voltage_v": 0.6}],
    ):
        bad_response = client.post(f"/api/models/{model_id}/predict", json={"records": bad})
        assert bad_response.status_code == 422, (bad, bad_response.text)

    csv_text = (
        "simulation_run_id,load_ohms,contact_voltage_v,current_a,note\n"
        "csv-1,12,1.2,0.8,ignored\n"
        "csv-2,6,0.05,1.9,ignored\n"
    )
    csv_response = client.post(
        f"/api/models/{model_id}/predict-csv",
        files={"file": ("unseen.csv", csv_text, "text/csv")},
    )
    assert csv_response.status_code == 200, csv_response.text
    csv_body = csv_response.json()
    assert csv_body["count"] == 2
    assert [item["record_id"] for item in csv_body["predictions"]] == ["csv-1", "csv-2"]
    assert csv_body["predictions"][0]["features"]["resistance_ratio"] == pytest.approx(30.0)
    assert csv_body["counts"]["Normal"] + csv_body["counts"]["Faulty / Loose"] == 2

    missing_column = client.post(
        f"/api/models/{model_id}/predict-csv",
        files={"file": ("bad.csv", "load_ohms,contact_voltage_v\n12,1.0\n", "text/csv")},
    )
    assert missing_column.status_code == 422
    bad_values = client.post(
        f"/api/models/{model_id}/predict-csv",
        files={"file": ("bad.csv", "load_ohms,contact_voltage_v,current_a\n12,abc,1.0\n", "text/csv")},
    )
    assert bad_values.status_code == 422
    empty_csv = client.post(
        f"/api/models/{model_id}/predict-csv", files={"file": ("empty.csv", b"", "text/csv")}
    )
    assert empty_csv.status_code == 422
    assert client.post(f"/api/models/missing/predict-csv", files={"file": ("x.csv", csv_text, "text/csv")}).status_code == 404


def test_reference_change_invalidates_models_and_blocks_stale_use(client):
    rows = simulation_rows(10)
    dataset = import_fixture_dataset(client, rows, "Stale reference fixture")
    model = _train(client, dataset["id"])
    model_id = model["id"]
    assert model["stale"] is False

    features_before = client.get(f"/api/datasets/{dataset['id']}/features?limit=1").json()
    ratio_before = features_before["preview"][0]["features"]["resistance_ratio"]

    updated = client.put("/api/settings/reference-resistance", json={"value": 0.1})
    assert updated.status_code == 200
    body = updated.json()
    assert body["reference_resistance_ohm"] == 0.1
    assert body["invalidated_models"] == 1
    assert client.get("/api/settings").json()["reference_resistance_ohm"] == 0.1

    stale = client.get(f"/api/models/{model_id}")
    assert stale.status_code == 200
    stale_body = stale.json()
    assert stale_body["stale"] is True
    assert "Reference resistance changed" in stale_body["stale_reason"]
    assert stale_body["status"] == "stale"
    assert stale_body["metrics"] is None
    assert stale_body["confusion_matrix"] is None
    assert stale_body["per_load"] == []
    assert stale_body["feature_importance"] is None
    assert stale_body["tree"] is None
    assert stale_body["analytical_summary"] is None

    listing = client.get(f"/api/models?dataset_id={dataset['id']}").json()["models"]
    assert listing[0]["stale"] is True
    assert listing[0]["metrics"] is None

    blocked_predictions = client.get(f"/api/models/{model_id}/predictions")
    assert blocked_predictions.status_code == 409
    assert blocked_predictions.json()["detail"] == stale_body["stale_reason"]
    assert blocked_predictions.json()["errors"] == {"model_id": model_id, "stale": True}
    blocked_predict = client.post(
        f"/api/models/{model_id}/predict",
        json={"records": [{"load_ohms": 12, "contact_voltage_v": 0.6, "current_a": 0.95}]},
    )
    assert blocked_predict.status_code == 409
    assert blocked_predict.json()["detail"] == stale_body["stale_reason"]

    same = client.put("/api/settings/reference-resistance", json={"value": 0.1})
    assert same.status_code == 200
    assert same.json()["invalidated_models"] == 0
    for invalid_value in (0, -0.1, "abc"):
        bad = client.put("/api/settings/reference-resistance", json={"value": invalid_value})
        assert bad.status_code == 422
    assert client.put("/api/settings/reference-resistance", json={"value": 0.1, "extra": 1}).status_code == 422

    features_after = client.get(f"/api/datasets/{dataset['id']}/features?limit=1").json()
    assert features_after["reference_resistance_ohm"] == 0.1
    assert features_after["preview"][0]["features"]["resistance_ratio"] == pytest.approx(ratio_before / 2)

    retrained = _train(client, dataset["id"])
    assert retrained["stale"] is False
    assert retrained["feature_config"]["reference_resistance_ohm"] == 0.1
    prediction = client.post(
        f"/api/models/{retrained['id']}/predict",
        json={"records": [{"load_ohms": 12, "contact_voltage_v": 1.2, "current_a": 0.8}]},
    )
    assert prediction.status_code == 200
    assert prediction.json()["reference_resistance_ohm"] == 0.1
    assert prediction.json()["predictions"][0]["features"]["resistance_ratio"] == pytest.approx(15.0)
    # The stale model remains stale in history after retraining.
    assert client.get(f"/api/models/{model_id}").json()["stale"] is True


def test_dataset_replacement_and_deletion_invalidate_models(client):
    rows = simulation_rows(10)
    dataset = import_fixture_dataset(client, rows, "Replace fixture")
    model = _train(client, dataset["id"])
    original_hash = dataset["content_hash"]

    changed = [dict(row) for row in rows]
    for row in changed:
        row["contact_voltage_v"] = float(row["contact_voltage_v"]) + 0.001
        row["current_a"] = float(row["current_a"]) + 0.0005
    replacement = client.put(
        f"/api/datasets/{dataset['id']}/import",
        files={"file": ("replacement.csv", rows_to_csv(changed), "text/csv")},
    )
    assert replacement.status_code == 200, replacement.text
    updated = replacement.json()
    assert updated["version"] == 2
    assert updated["content_hash"] != original_hash
    assert updated["row_count"] == 200

    stale = client.get(f"/api/models/{model['id']}").json()
    assert stale["stale"] is True
    assert stale["stale_reason"] == "Source dataset data changed; retrain required."
    assert stale["metrics"] is None
    assert client.get(f"/api/models/{model['id']}/predictions").status_code == 409
    assert client.post(
        f"/api/models/{model['id']}/predict",
        json={"records": [{"load_ohms": 12, "contact_voltage_v": 0.6, "current_a": 0.95}]},
    ).status_code == 409

    invalid_replacement = client.put(
        f"/api/datasets/{dataset['id']}/import",
        files={"file": ("bad.csv", "load_ohms,contact_voltage_v\n12,1.0\n", "text/csv")},
    )
    assert invalid_replacement.status_code == 422
    detail = client.get(f"/api/datasets/{dataset['id']}?limit=0").json()
    assert detail["version"] == 2
    assert detail["row_count"] == 200

    retrained = _train(client, dataset["id"])
    assert retrained["stale"] is False
    assert retrained["dataset_version"] == 2
    assert retrained["dataset_hash"] == updated["content_hash"]

    fresh_models = client.get("/api/models").json()["models"]
    assert len(fresh_models) == 2
    assert [item["stale"] for item in fresh_models] == [False, True]

    # Deleting the dataset removes its model rows (cascade) and clears active setting.
    deleted = client.delete(f"/api/datasets/{dataset['id']}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "dataset_id": dataset["id"]}
    assert client.get(f"/api/models/{model['id']}").status_code == 404
    assert client.get(f"/api/models/{retrained['id']}").status_code == 404
    assert client.get("/api/settings").json()["active_dataset_id"] is None
    assert client.delete(f"/api/datasets/{dataset['id']}").status_code == 404
    assert client.get(f"/api/datasets/{dataset['id']}/analysis").status_code == 404
    assert client.get(f"/api/datasets/{dataset['id']}/features").status_code == 404
    assert client.get(f"/api/datasets/{dataset['id']}/export").status_code == 404


def test_analysis_endpoints_reject_unknown_resources(client):
    assert client.get("/api/datasets/missing/analysis").status_code == 404
    assert client.get("/api/datasets/missing/features").status_code == 404
    assert client.get("/api/datasets/missing/export").status_code == 404
    assert client.put(
        "/api/datasets/missing/import", files={"file": ("x.csv", "load_ohms,contact_voltage_v,current_a\n12,1,1\n", "text/csv")}
    ).status_code == 404
    assert client.get("/api/unknown-route").status_code == 404


def test_simulation_service_unavailable_without_ngspice(client, monkeypatch):
    import backend.services.simulation as simulation

    monkeypatch.setattr(simulation.shutil, "which", lambda name: None)
    config = {
        "source_voltage_v": 12,
        "circuit_type": "DC series",
        "ranges": {
            "normal": "0.035-0.090",
            "early_loose": "0.075-0.160",
            "moderate_loose": "0.160-0.350",
            "severe_loose": "0.350-0.600",
        },
        "voltage_noise_mv": 2,
        "current_noise_ma": 2,
        "repeated_runs": 1,
        "load_resistances_ohms": [12],
    }
    response = client.post("/api/simulate", json=config)
    assert response.status_code == 503
    assert "no substitute data was generated" in response.json()["detail"]
    assert client.get("/api/datasets").json()["datasets"] == []


def test_simulation_with_mocked_ngspice_persists_real_rows(client, monkeypatch):
    import backend.services.simulation as simulation

    calls: list[list[str]] = []

    class Result:
        def __init__(self, stdout: str):
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    def fake_run(command, capture_output, text, timeout):
        calls.append(command)
        deck = command[-1]
        assert deck.endswith("circuit.cir")
        with open(deck, encoding="ascii") as handle:
            content = handle.read()
        assert "V1 source 0 DC 12" in content
        assert "Rload contact 0 6" in content or "Rload contact 0 12" in content
        assert "Rcontact source contact " in content
        return Result("v(source)-v(contact) = 1.5e-01\n-i(v1) = 9.5e-01\n")

    monkeypatch.setattr(simulation.shutil, "which", lambda name: "/usr/bin/ngspice" if name == "ngspice" else None)
    monkeypatch.setattr(simulation.subprocess, "run", fake_run)
    config = {
        "source_voltage_v": 12,
        "circuit_type": "DC series",
        "ranges": {
            "normal": "0.035-0.090",
            "early_loose": "0.075-0.160",
            "moderate_loose": "0.160-0.350",
            "severe_loose": "0.350-0.600",
        },
        "voltage_noise_mv": 0,
        "current_noise_ma": 0,
        "repeated_runs": 2,
        "load_resistances_ohms": [6, 12],
    }
    response = client.post("/api/simulate", json=config)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["engine"] == "ngspice"
    assert len(body["rows"]) == 4 * 2 * 2
    assert len(calls) == 16
    expected_counts = {"Normal": 4, "Faulty / Loose": 12}
    assert body["dataset"]["row_count"] == 16
    assert body["dataset"]["class_distribution"] == expected_counts
    assert body["dataset"]["labeled"] is True
    assert body["dataset"]["source"] == "ngspice backend"
    assert "rows" not in body["dataset"]
    first = body["rows"][0]
    assert first["severity"] == "Normal"
    assert first["load_ohms"] == 6
    assert first["voltage_noise_mv"] == 0
    assert first["current_noise_ma"] == 0
    assert first["ideal_contact_voltage_v"] == pytest.approx(0.15)
    assert first["ideal_current_a"] == pytest.approx(0.95)
    assert first["contact_voltage_v"] == pytest.approx(0.15)
    assert first["current_a"] == pytest.approx(0.95)
    assert 0.035 <= first["contact_resistance_ohms"] <= 0.09
    ids = [row["simulation_run_id"] for row in body["rows"]]
    assert len(ids) == len(set(ids))
    for row in body["rows"]:
        assert "severity" in row and row["severity"] in ("Normal", "Early loose", "Moderate loose", "Severe loose")
        assert row["load_ohms"] in (6, 12)
        assert row["seed"] in (0, 1)

    detail = client.get(f"/api/datasets/{body['dataset']['id']}?limit=100").json()
    assert detail["returned_rows"] == 16
    assert detail["rows"][0]["contact_voltage_v"] == pytest.approx(0.15)

    # The generated dataset can immediately be used for training and analysis.
    assert client.get(f"/api/datasets/{body['dataset']['id']}/analysis").status_code == 200
    trained = _train(client, body["dataset"]["id"])
    assert trained["stale"] is False


def test_simulation_config_validation_with_mocked_ngspice(client, monkeypatch):
    import backend.services.simulation as simulation

    monkeypatch.setattr(simulation.shutil, "which", lambda name: "ngspice")
    base = {
        "source_voltage_v": 12,
        "ranges": {
            "normal": "0.035-0.090",
            "early_loose": "0.075-0.160",
            "moderate_loose": "0.160-0.350",
            "severe_loose": "0.350-0.600",
        },
        "voltage_noise_mv": 2,
        "current_noise_ma": 2,
        "repeated_runs": 1,
        "load_resistances_ohms": [12],
    }
    invalid_configs = [
        {**base, "source_voltage_v": 0},
        {**base, "source_voltage_v": "abc"},
        {**base, "repeated_runs": 1.5},
        {**base, "repeated_runs": 0},
        {**base, "repeated_runs": 1001},
        {**base, "load_resistances_ohms": []},
        {**base, "load_resistances_ohms": [0]},
        {**base, "load_resistances_ohms": "12"},
        {**base, "voltage_noise_mv": -1},
        {**base, "ranges": {**base["ranges"], "normal": "0.09-0.03"}},
        {**base, "ranges": {**base["ranges"], "normal": "bad"}},
        {**base, "ranges": "bad"},
        {**base, "ranges": {k: v for k, v in base["ranges"].items() if k != "normal"}},
        "not-an-object",
    ]
    for config in invalid_configs:
        response = client.post("/api/simulate", json=config)
        assert response.status_code in (400, 422), (config, response.text)
    assert client.get("/api/datasets").json()["datasets"] == []

    class FailedRun:
        returncode = 1
        stdout = ""
        stderr = "simulation failed"

    def fail_run(*args, **kwargs):
        return FailedRun()

    monkeypatch.setattr(simulation.subprocess, "run", fail_run)
    failed = client.post("/api/simulate", json=base)
    assert failed.status_code == 503
    assert "ngspice failed" in failed.json()["detail"]
    assert client.get("/api/datasets").json()["datasets"] == []

    class BadOutput:
        returncode = 0
        stdout = "no numbers here"
        stderr = ""

    monkeypatch.setattr(simulation.subprocess, "run", lambda *a, **k: BadOutput())
    bad_output = client.post("/api/simulate", json=base)
    assert bad_output.status_code == 503
    assert "operating point" in bad_output.json()["detail"]
    assert client.get("/api/datasets").json()["datasets"] == []
