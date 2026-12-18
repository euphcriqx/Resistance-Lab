"""Pydantic request schemas for the FastAPI layer."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import MAX_PREDICTION_ROWS, MAX_TREE_DEPTH


class TrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1)
    classifier: Literal["decision_tree", "random_forest"] = "decision_tree"
    purpose: Literal["detection", "pilot"] = "detection"
    test_percent: float = Field(default=25.0, ge=10.0, le=50.0, allow_inf_nan=False)
    split_seed: int = Field(default=42, ge=0, le=4_294_967_295)

    criterion: Literal["gini", "entropy", "log_loss"] = "gini"
    max_depth: int | None = Field(default=5, ge=1, le=MAX_TREE_DEPTH)
    min_samples_split: int = Field(default=2, ge=2, le=100_000)
    min_samples_leaf: int = Field(default=1, ge=1, le=100_000)
    max_features: Literal["sqrt", "log2"] | None = None
    class_weight: Literal["balanced"] | None = None
    ccp_alpha: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    min_impurity_decrease: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    n_estimators: int = Field(default=100, ge=10, le=500)


class MeasurementRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str | None = Field(default=None, max_length=200)
    load_ohms: float = Field(gt=0, allow_inf_nan=False)
    contact_voltage_v: float = Field(ge=0, allow_inf_nan=False)
    current_a: float = Field(gt=0, allow_inf_nan=False)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[MeasurementRecord] = Field(min_length=1, max_length=MAX_PREDICTION_ROWS)


class ReferenceResistanceUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float = Field(gt=0, allow_inf_nan=False)
