"""Operational alert triage queue endpoint (`/api/v1/alerts`) with zero ground-truth fields."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_score_repo, verify_optional_api_key
from api.schemas import AlertQueueItem, PaginatedAlertsResponse
from domain.enums import DataSplit, DatasetId, RiskTier
from storage.repositories import ScoreRepository

router = APIRouter(
    prefix="/alerts",
    tags=["alerts"],
    dependencies=[Depends(verify_optional_api_key)],
)


@router.get("", response_model=PaginatedAlertsResponse, summary="Paginated sortable alert triage queue")
def list_alerts(
    dataset_id: DatasetId = Query(...),
    split: DataSplit | None = Query(default=None),
    risk_tier: RiskTier | None = Query(default=None),
    min_score: float = Query(default=0.0, ge=0.0, le=100.0),
    sort_by: Literal["risk_score", "temporal_index", "calibrated_probability", "graph_contrib_ratio"] = Query(
        default="risk_score"
    ),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    score_repo: ScoreRepository = Depends(get_score_repo),
) -> PaginatedAlertsResponse:
    rows, total = score_repo.list_alerts(
        dataset_id,
        split=split.value if split else None,
        risk_tier=risk_tier.value if risk_tier else None,
        min_score=min_score,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
    )
    items = [AlertQueueItem.model_validate(r) for r in rows]
    return PaginatedAlertsResponse(
        dataset_id=dataset_id,
        total=total,
        page=page,
        page_size=page_size,
        sort_by=sort_by,
        sort_order=sort_order,
        items=items,
    )
