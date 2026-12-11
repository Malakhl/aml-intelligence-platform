"""Strictly gated research-audit endpoint (`GET /api/v1/evaluation/labels/{dataset_id}/{record_id}`).

This is the ONLY router in `backend/src/api/routers/` permitted to import `EvaluationLabelRepository`.
When `ENABLE_EVALUATION_LABEL_ENDPOINT=false` (default), every call fails fast with HTTP 403.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_app_settings, get_sqlite_db_path, verify_optional_api_key
from core.config import Settings
from domain.contracts import EvaluationLabelAuditDTO
from domain.enums import DatasetId
from storage.repositories import EvaluationLabelRepository

router = APIRouter(
    prefix="/evaluation",
    tags=["evaluation_audit"],
    dependencies=[Depends(verify_optional_api_key)],
)


@router.get(
    "/labels/{dataset_id}/{record_id}",
    response_model=EvaluationLabelAuditDTO,
    summary="Isolated research-audit ground truth (403 when disabled)",
)
def get_evaluation_label_audit(
    dataset_id: DatasetId,
    record_id: str,
    settings: Settings = Depends(get_app_settings),
    db_path: Path = Depends(get_sqlite_db_path),
) -> EvaluationLabelAuditDTO:
    if not settings.enable_evaluation_label_endpoint:
        raise HTTPException(
            status_code=403,
            detail="Evaluation ground-truth audit endpoint is disabled (ENABLE_EVALUATION_LABEL_ENDPOINT=false).",
        )
    repo = EvaluationLabelRepository(db_path)
    label_dto = repo.get_label(dataset_id, record_id)
    if label_dto is None:
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation label not found for {dataset_id.value}/{record_id}.",
        )
    return label_dto
