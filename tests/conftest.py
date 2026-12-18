"""Shared fixtures and physically computed simulation data for the test suite.

The fixture rows are synthetic test data generated from Ohm's law; they are not
presented as app data. The application itself only creates datasets from
imported CSV or ngspice simulations.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app

SEVERITIES = [
    ("Normal", (0.035, 0.090)),
    ("Early loose", (0.075, 0.160)),
    ("Moderate loose", (0.160, 0.350)),
    ("Severe loose", (0.350, 0.600)),
]
LOADS = [6, 9, 12, 18, 24]
SOURCE_VOLTAGE = 12.0


def simulation_rows(
    runs: int = 10,
    *,
    severities: list[tuple[str, tuple[float, float]]] | None = None,
    loads: list[int] | None = None,
    zero_noise: bool = True,
) -> list[dict[str, Any]]:
    sevs = severities or SEVERITIES
    load_values = loads or LOADS
    rows: list[dict[str, Any]] = []
    for seed in range(runs):
        for severity_index, (severity, (low, high)) in enumerate(sevs):
            for load in load_values:
                rng = random.Random(seed * 100_000 + severity_index * 1_000 + load * 17 + 5)
                contact_r = rng.uniform(low, high)
                ideal_current = SOURCE_VOLTAGE / (contact_r + load)
                ideal_voltage = ideal_current * contact_r
                voltage_noise = 0.0 if zero_noise else rng.gauss(0, 0.0002)
                current_noise = 0.0 if zero_noise else rng.gauss(0, 0.0001)
                rows.append(
                    {
                        "simulation_run_id": f"S{seed + 1:03d}-L{load}-{severity.replace(' ', '')}",
                        "seed": seed,
                        "severity": severity,
                        "load_ohms": load,
                        "contact_resistance_ohms": contact_r,
                        "contact_voltage_v": max(0.0, ideal_voltage + voltage_noise),
                        "current_a": max(1e-9, ideal_current + current_noise),
                        "ideal_contact_voltage_v": ideal_voltage,
                        "ideal_current_a": ideal_current,
                        "voltage_noise_mv": 2.0,
                        "current_noise_ma": 2.0,
                    }
                )
    return rows


def rows_to_csv(rows: list[dict[str, Any]]) -> str:
    return pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(tmp_path / "resistance-test.db")
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def fixture_rows() -> list[dict[str, Any]]:
    return simulation_rows(10)


def import_fixture_dataset(client: TestClient, rows: list[dict[str, Any]], name: str = "Test simulation") -> dict[str, Any]:
    response = client.post(
        "/api/datasets/import",
        files={"file": ("simulation.csv", rows_to_csv(rows), "text/csv")},
        data={"name": name},
    )
    assert response.status_code == 201, response.text
    return response.json()
