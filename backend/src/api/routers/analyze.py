"""Scoring, SHAP explainability, and case-packet endpoints (`/api/v1/analyze`, `/api/v1/cases`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from api.dependencies import (
    build_adapter_registry,
    default_feature_track,
    get_app_settings,
    get_investigation_repo,
    verify_optional_api_key,
)
from api.schemas import AnalyzeRequest, CaseDetailResponse, InvestigationDetailResponse
from core.config import Settings
from domain.contracts import CanonicalRiskAssessment
from domain.enums import DatasetId
from graph.pattern_detector import detect_graph_patterns
from storage.repositories import InvestigationRepository

router = APIRouter(
    tags=["analyze"],
    dependencies=[Depends(verify_optional_api_key)],
)


@router.post("/analyze", response_model=CanonicalRiskAssessment, summary="Score and explain a record")
def analyze_record(
    req: AnalyzeRequest,
    settings: Settings = Depends(get_app_settings),
) -> CanonicalRiskAssessment:
    adapter = build_adapter_registry(settings).get(req.dataset_id)
    track = req.feature_track or default_feature_track(req.dataset_id)
    try:
        return adapter.score_and_explain(
            req.record_id,
            feature_track=track,
            hops=req.hops,
            max_nodes=req.max_nodes,
            top_k=req.top_k,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/cases/{dataset_id}/{record_id}",
    response_model=CaseDetailResponse,
    summary="Full forensic case packet without ground-truth labels",
)
def get_case_detail(
    dataset_id: DatasetId,
    record_id: str,
    hops: int = Query(default=2, ge=1, le=3),
    max_nodes: int = Query(default=120, ge=10, le=200),
    top_k: int = Query(default=10, ge=1, le=50),
    feature_track: str | None = Query(default=None),
    settings: Settings = Depends(get_app_settings),
    inv_repo: InvestigationRepository = Depends(get_investigation_repo),
) -> CaseDetailResponse:
    adapter = build_adapter_registry(settings).get(dataset_id)
    track = feature_track or default_feature_track(dataset_id)
    try:
        assessment = adapter.score_and_explain(
            record_id,
            feature_track=track,
            hops=hops,
            max_nodes=max_nodes,
            top_k=top_k,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    pattern_report = detect_graph_patterns(assessment.subgraph, settings=settings)
    recent = inv_repo.list_investigations(dataset_id=dataset_id, record_id=record_id, limit=1)
    latest_inv = None
    if recent:
        full_inv = inv_repo.get_investigation(str(recent[0]["investigation_id"]))
        if full_inv is not None:
            latest_inv = InvestigationDetailResponse.model_validate(full_inv)

    return CaseDetailResponse(
        dataset_id=dataset_id,
        record_id=record_id,
        assessment=assessment,
        pattern_report=pattern_report,
        latest_investigation=latest_inv,
    )
