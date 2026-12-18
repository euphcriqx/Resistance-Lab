"""Classifier training, model registry, evaluation, and prediction endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile

from ..config import MAX_CSV_BYTES
from ..database import Database
from ..errors import ValidationAppError
from ..schemas import PredictRequest, TrainingRequest
from ..services import models as model_service

router = APIRouter(prefix="/models")


def get_db(request: Request) -> Database:
    return request.app.state.db


@router.post("", status_code=201)
def train_model(payload: TrainingRequest, db: Database = Depends(get_db)) -> dict[str, Any]:
    return model_service.train_model(db, payload)


@router.get("")
def list_models(
    dataset_id: str | None = Query(default=None),
    purpose: str | None = Query(default=None),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if purpose is not None and purpose not in ("detection", "pilot"):
        raise ValidationAppError("purpose must be 'detection' or 'pilot'.")
    return {"models": model_service.list_models(db, dataset_id=dataset_id, purpose=purpose)}


@router.get("/{model_id}")
def get_model(model_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    return model_service.get_model(db, model_id)


@router.get("/{model_id}/predictions")
def get_model_predictions(model_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    return model_service.get_model_predictions(db, model_id)


@router.post("/{model_id}/predict")
def predict(model_id: str, payload: PredictRequest, db: Database = Depends(get_db)) -> dict[str, Any]:
    return model_service.predict_unseen(db, model_id, payload.records)


@router.post("/{model_id}/predict-csv")
async def predict_csv(
    model_id: str,
    file: UploadFile = File(...),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    raw = await file.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValidationAppError("CSV file exceeds the 10 MB upload limit.")
    if not raw:
        raise ValidationAppError("CSV file is empty.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationAppError("CSV file must be UTF-8 encoded text.") from exc
    return model_service.predict_csv_text(db, model_id, text)
