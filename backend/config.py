"""Application-wide constants and paths."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

DEFAULT_DB_PATH = BASE_DIR / "data" / "resistance_lab.db"
DEFAULT_REFERENCE_RESISTANCE = 0.050

FEATURE_SCHEMA_VERSION = "electrical-v1"

FEATURE_NAMES = (
    "contact_voltage_v",
    "current_a",
    "estimated_contact_resistance_ohm",
    "load_ohms",
    "load_normalized_resistance",
    "resistance_ratio",
    "contact_power_w",
)

FEATURE_LABELS = (
    "Contact voltage drop (V)",
    "Current (A)",
    "Estimated contact resistance (Ω)",
    "Load resistance (Ω)",
    "Load-normalized resistance (Ω/Ω)",
    "Resistance ratio (Ω/Ω)",
    "Contact power dissipation (W)",
)

CLASS_LABELS = {0: "Normal", 1: "Faulty / Loose"}
SEVERITIES = ("Normal", "Early loose", "Moderate loose", "Severe loose", "Faulty / Loose")

MAX_CSV_BYTES = 10 * 1024 * 1024
MAX_DATASET_ROWS = 50_000
MAX_PREDICTION_ROWS = 5_000
MAX_TREE_DEPTH = 50


def resolve_db_path() -> Path:
    override = os.environ.get("RESISTANCE_LAB_DB_PATH")
    return Path(override).expanduser().resolve() if override else DEFAULT_DB_PATH
