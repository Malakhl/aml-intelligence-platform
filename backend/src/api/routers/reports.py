"""Structured SAR report listing, JSON inspection, and JSON/HTML/PDF export endpoints (`/api/v1/reports`)."""

from __future__ import annotations

import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from api.dependencies import (
    build_adapter_registry,
    default_feature_track,
    get_app_settings,
    get_investigation_repo,
    get_score_repo,
    verify_optional_api_key,
)
from api.schemas import PaginatedReportsResponse, SarReportListItem
from core.config import Settings
from core.exceptions import ConfigurationError
from domain.enums import DatasetId, DispositionStatus
from graph.pattern_detector import detect_graph_patterns
from reporting.sar_exporter import (
    StructuredSarReport,
    build_structured_sar_report,
    render_sar_html,
    render_sar_json,
    render_sar_pdf,
)
from storage.repositories import InvestigationRepository, ScoreRepository

router = APIRouter(
    prefix="/reports",
    tags=["reports"],
    dependencies=[Depends(verify_optional_api_key)],
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def _build_sar_for_investigation(
    investigation_id: str,
    *,
    settings: Settings,
    inv_repo: InvestigationRepository,
    score_repo: ScoreRepository,
) -> StructuredSarReport:
    if not _SAFE_ID_RE.match(investigation_id):
        raise HTTPException(status_code=422, detail="Invalid investigation_id format.")
    inv = inv_repo.get_investigation(investigation_id)
    if inv is None:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")

    ds_id = DatasetId(str(inv["dataset_id"]))
    record_id = str(inv["record_id"])
    scored_meta = score_repo.get_scored_record(ds_id, record_id, model_run_id=inv.get("model_run_id"))
    if scored_meta is None:
        scored_meta = score_repo.get_scored_record(ds_id, record_id)

    feature_track = (
        str(scored_meta["feature_track"])
        if scored_meta is not None
        else default_feature_track(ds_id)
    )
    adapter = build_adapter_registry(settings).get(ds_id)
    try:
        assessment = adapter.score_and_explain(
            record_id,
            feature_track=feature_track,
            run_id=str(inv.get("model_run_id")) if inv.get("model_run_id") else None,
        )
    except ConfigurationError:
        assessment = adapter.score_and_explain(record_id, feature_track=feature_track)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    rules = settings.load_yaml_config("typologies.yaml")
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)
    return build_structured_sar_report(
        investigation=inv,
        assessment=assessment,
        pattern_report=pattern_report,
        typology_rules=rules,
        risk_tiers=settings.load_yaml_config("models.yaml")["risk_tiers"],
    )


@router.get("", response_model=PaginatedReportsResponse, summary="List available SAR reports")
def list_reports(
    dataset_id: DatasetId | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    inv_repo: InvestigationRepository = Depends(get_investigation_repo),
) -> PaginatedReportsResponse:
    rows, total = inv_repo.list_investigations_paginated(
        dataset_id=dataset_id,
        page=page,
        page_size=page_size,
    )
    items = [
        SarReportListItem(
            report_id=f"sar_{r['investigation_id']}",
            investigation_id=str(r["investigation_id"]),
            dataset_id=DatasetId(str(r["dataset_id"])),
            record_id=str(r["record_id"]),
            recommended_action=str(r["recommended_action"]),
            grounding_verified=bool(r["grounding_verified"]),
            analyst_disposition=str(r.get("analyst_disposition") or DispositionStatus.PENDING.value),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )
        for r in rows
    ]
    return PaginatedReportsResponse(total=total, page=page, page_size=page_size, items=items)


@router.get("/{investigation_id}", response_model=StructuredSarReport, summary="Preview structured SAR JSON report")
def get_sar_report(
    investigation_id: str,
    settings: Settings = Depends(get_app_settings),
    inv_repo: InvestigationRepository = Depends(get_investigation_repo),
    score_repo: ScoreRepository = Depends(get_score_repo),
) -> StructuredSarReport:
    return _build_sar_for_investigation(
        investigation_id,
        settings=settings,
        inv_repo=inv_repo,
        score_repo=score_repo,
    )


@router.get("/{investigation_id}/export", summary="Download structured SAR report in JSON, HTML, or PDF format")
def export_sar_report(
    investigation_id: str,
    format: Literal["json", "html", "pdf"] = Query(...),
    settings: Settings = Depends(get_app_settings),
    inv_repo: InvestigationRepository = Depends(get_investigation_repo),
    score_repo: ScoreRepository = Depends(get_score_repo),
) -> Response:
    sar = _build_sar_for_investigation(
        investigation_id,
        settings=settings,
        inv_repo=inv_repo,
        score_repo=score_repo,
    )
    safe_filename = f"{sar.header.report_id}.{format}"
    headers = {"Content-Disposition": f'attachment; filename="{safe_filename}"'}

    if format == "json":
        return Response(content=render_sar_json(sar), media_type="application/json", headers=headers)
    if format == "html":
        return Response(content=render_sar_html(sar), media_type="text/html; charset=utf-8", headers=headers)
    return Response(content=render_sar_pdf(sar), media_type="application/pdf", headers=headers)
