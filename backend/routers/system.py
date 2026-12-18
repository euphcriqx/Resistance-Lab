"""System, settings, health, and simulation endpoints."""
from __future__ import annotations

import platform
import shutil
import sqlite3
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from fastapi import APIRouter, Body, Depends, Request

from ..config import FEATURE_SCHEMA_VERSION
from ..database import Database
from ..schemas import ReferenceResistanceUpdate
from ..services import datasets as dataset_service
from ..services.models import library_versions
from ..services.simulation import simulate_rows

router = APIRouter()


def get_db(request: Request) -> Database:
    return request.app.state.db


@router.get("/health")
def health(db: Database = Depends(get_db)) -> dict[str, Any]:
    versions = library_versions()
    versions.update(
        {
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "fastapi": _package_version("fastapi"),
        }
    )
    return {
        "status": "ok",
        "ngspice_available": bool(shutil.which("ngspice")),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "reference_resistance_ohm": dataset_service.get_reference_resistance(db),
        "active_dataset_id": dataset_service.get_active_dataset_id(db),
        "versions": versions,
    }


def _package_version(name: str) -> str:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


@router.get("/settings")
def get_settings(db: Database = Depends(get_db)) -> dict[str, Any]:
    return {
        "reference_resistance_ohm": dataset_service.get_reference_resistance(db),
        "active_dataset_id": dataset_service.get_active_dataset_id(db),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
    }


@router.put("/settings/reference-resistance")
def update_reference_resistance(
    payload: ReferenceResistanceUpdate, db: Database = Depends(get_db)
) -> dict[str, Any]:
    reference, invalidated = dataset_service.set_reference_resistance(db, payload.value)
    return {
        "reference_resistance_ohm": reference,
        "invalidated_models": invalidated,
        "active_dataset_id": dataset_service.get_active_dataset_id(db),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
    }


@router.post("/simulate", status_code=201)
def simulate(config: Any = Body(...), db: Database = Depends(get_db)) -> dict[str, Any]:
    rows = simulate_rows(config)
    timestamp = datetime.now(timezone.utc).isoformat()
    dataset = dataset_service.create_dataset(
        db,
        name=f"ngspice simulation · {timestamp}",
        rows=rows,
        source="ngspice backend",
        origin={"engine": "ngspice", "config": config},
        expect_labels=True,
    )
    dataset.pop("rows", None)
    return {"engine": "ngspice", "rows": rows, "dataset": dataset}
