"""Dataset import, listing, analysis, feature preview, replacement, and export."""
from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import Response

from ..config import MAX_CSV_BYTES
from ..database import Database
from ..errors import ValidationAppError
from ..services import datasets as dataset_service

router = APIRouter(prefix="/datasets")


def get_db(request: Request) -> Database:
    return request.app.state.db


def _strip_rows(dataset: dict[str, Any]) -> dict[str, Any]:
    dataset = dict(dataset)
    dataset.pop("rows", None)
    dataset.pop("returned_rows", None)
    return dataset


async def _read_upload(upload: UploadFile) -> str:
    raw = await upload.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValidationAppError("CSV file exceeds the 10 MB upload limit.")
    if not raw:
        raise ValidationAppError("CSV file is empty.")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationAppError("CSV file must be UTF-8 encoded text.") from exc


@router.get("")
def list_datasets(db: Database = Depends(get_db)) -> dict[str, Any]:
    return {
        "datasets": dataset_service.list_datasets(db),
        "active_dataset_id": dataset_service.get_active_dataset_id(db),
    }


@router.post("/import", status_code=201)
async def import_dataset(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    text = await _read_upload(file)
    dataset_name = (name or "").strip() or (file.filename or "Imported dataset")
    dataset = dataset_service.import_csv_dataset(db, text, name=dataset_name)
    return _strip_rows(dataset)


@router.get("/{dataset_id}")
def get_dataset(
    dataset_id: str,
    limit: int = Query(default=1000, ge=0, le=5000),
    offset: int = Query(default=0, ge=0),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    return dataset_service.get_dataset(db, dataset_id, limit=limit, offset=offset)


@router.put("/{dataset_id}/import")
async def replace_dataset(
    dataset_id: str,
    file: UploadFile = File(...),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    dataset_service.get_dataset(db, dataset_id, limit=0)
    text = await _read_upload(file)
    dataset = dataset_service.import_csv_replacement(db, dataset_id, text)
    return _strip_rows(dataset)


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    dataset_service.delete_dataset(db, dataset_id)
    return {"deleted": True, "dataset_id": dataset_id}


@router.post("/{dataset_id}/activate")
def activate_dataset(dataset_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    dataset = dataset_service.activate_dataset(db, dataset_id)
    return _strip_rows(dataset)


@router.get("/{dataset_id}/analysis")
def dataset_analysis(dataset_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    reference = dataset_service.get_reference_resistance(db)
    return dataset_service.build_analysis(db, dataset_id, reference)


@router.get("/{dataset_id}/features")
def dataset_features(
    dataset_id: str,
    limit: int = Query(default=500, ge=0, le=5000),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    return dataset_service.build_feature_preview(db, dataset_id, limit=limit)


@router.get("/{dataset_id}/export")
def export_dataset(dataset_id: str, db: Database = Depends(get_db)) -> Response:
    dataset = dataset_service.get_dataset(db, dataset_id, limit=0)
    csv_text = dataset_service.export_dataset_csv(db, dataset_id)
    fallback = re.sub(r"[^A-Za-z0-9._-]+", "_", dataset["name"]).strip("_") or "dataset"
    headers = {
        "Content-Disposition": f'attachment; filename="resistance_lab_{fallback}.csv"',
        "X-Resistance-Lab-Dataset": dataset_id,
    }
    return Response(content=csv_text, media_type="text/csv; charset=utf-8", headers=headers)
