"""SQLite persistence layer and schema initialization."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import DEFAULT_REFERENCE_RESISTANCE, FEATURE_SCHEMA_VERSION

SCHEMA_VERSION = "1"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    origin_json TEXT,
    content_hash TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    row_count INTEGER NOT NULL,
    labeled INTEGER NOT NULL DEFAULT 0,
    class_distribution_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_rows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    row_index INTEGER NOT NULL,
    simulation_run_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    seed INTEGER,
    severity TEXT,
    label INTEGER,
    load_ohms REAL NOT NULL,
    contact_resistance_ohms REAL,
    contact_voltage_v REAL NOT NULL,
    current_a REAL NOT NULL,
    ideal_contact_voltage_v REAL,
    ideal_current_a REAL,
    voltage_noise_mv REAL,
    current_noise_ma REAL,
    UNIQUE (dataset_id, row_index)
);

CREATE INDEX IF NOT EXISTS idx_dataset_rows_dataset
    ON dataset_rows (dataset_id, row_index);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    dataset_hash TEXT NOT NULL,
    dataset_version INTEGER NOT NULL,
    name TEXT NOT NULL,
    purpose TEXT NOT NULL CHECK (purpose IN ('detection', 'pilot')),
    classifier TEXT NOT NULL,
    hyperparams_json TEXT NOT NULL,
    split_config_json TEXT NOT NULL,
    split_summary_json TEXT NOT NULL,
    feature_config_json TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    feature_names_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    confusion_matrix_json TEXT NOT NULL,
    per_load_json TEXT NOT NULL,
    analytical_summary TEXT NOT NULL,
    feature_importance_json TEXT NOT NULL,
    tree_json TEXT,
    model_blob BLOB NOT NULL,
    train_count INTEGER NOT NULL,
    test_count INTEGER NOT NULL,
    library_versions_json TEXT NOT NULL,
    stale INTEGER NOT NULL DEFAULT 0,
    stale_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_models_dataset
    ON models (dataset_id, created_at);
CREATE INDEX IF NOT EXISTS idx_models_purpose
    ON models (purpose, created_at);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    row_id INTEGER NOT NULL,
    row_index INTEGER NOT NULL,
    split TEXT NOT NULL,
    actual_label INTEGER NOT NULL,
    predicted_label INTEGER NOT NULL,
    probability_faulty REAL NOT NULL,
    correct INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_model
    ON predictions (model_id, id);
"""


class Database:
    """Small SQLite gateway. Every operation uses a short-lived connection."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def init_schema(self) -> None:
        with self.connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA_SQL)
            connection.execute(
                "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )
            connection.execute(
                "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('feature_schema_version', ?)",
                (FEATURE_SCHEMA_VERSION,),
            )
            connection.execute(
                "INSERT OR IGNORE INTO settings(key, value) VALUES ('reference_resistance_ohm', ?)",
                (json.dumps(DEFAULT_REFERENCE_RESISTANCE),),
            )


def get_setting(connection: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = connection.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row["value"])
    except (TypeError, json.JSONDecodeError):
        return row["value"]


def set_setting(connection: sqlite3.Connection, key: str, value: Any) -> None:
    connection.execute(
        "INSERT INTO settings(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, json.dumps(value)),
    )
