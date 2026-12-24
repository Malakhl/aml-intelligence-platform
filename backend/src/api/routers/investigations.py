"""Four-agent LangGraph investigation orchestration, SSE streaming, and disposition endpoints."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from agents.graph import run_investigation
from agents.planner_copilot import run_planned_copilot_query
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.factory import create_llm_provider
from api.dependencies import (
    build_adapter_registry,
    default_feature_track,
    get_app_settings,
    get_investigation_repo,
    get_sqlite_db_path,
    verify_optional_api_key,
)
from api.schemas import (
    DispositionRequest,
    InvestigationDetailResponse,
    InvestigationRunRequest,
    InvestigationSummaryItem,
    PaginatedInvestigationsResponse,
    PlanQueryRequest,
    PlanQueryResponse,
)
from core.config import Settings
from core.exceptions import StaleInvestigationError
from domain.enums import DatasetId
from storage.repositories import InvestigationRepository

router = APIRouter(
    prefix="/investigations",
    tags=["investigations"],
    dependencies=[Depends(verify_optional_api_key)],
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def _format_sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


@router.get("", response_model=PaginatedInvestigationsResponse, summary="List persisted investigations")
def list_investigations(
    dataset_id: DatasetId | None = Query(default=None),
    record_id: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    inv_repo: InvestigationRepository = Depends(get_investigation_repo),
) -> PaginatedInvestigationsResponse:
    rows, total = inv_repo.list_investigations_paginated(
        dataset_id=dataset_id,
        record_id=record_id,
        page=page,
        page_size=page_size,
    )
    return PaginatedInvestigationsResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[InvestigationSummaryItem.model_validate(r) for r in rows],
    )


@router.post(
    "/{dataset_id}/{record_id}/run",
    response_model=InvestigationDetailResponse,
    summary="Execute 4-agent LangGraph investigation and persist grounded report",
)
def run_record_investigation(
    dataset_id: DatasetId,
    record_id: str,
    req: InvestigationRunRequest,
    settings: Settings = Depends(get_app_settings),
    db_path: Path = Depends(get_sqlite_db_path),
) -> InvestigationDetailResponse:
    adapter = build_adapter_registry(settings).get(dataset_id)
    track = req.feature_track or default_feature_track(dataset_id)
    try:
        assessment = adapter.score_and_explain(
            record_id,
            feature_track=track,
            hops=req.hops,
            max_nodes=req.max_nodes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    provider = DeterministicLLMProvider() if req.mode == "deterministic" else create_llm_provider(settings)
    result = run_investigation(
        assessment,
        provider=provider,
        settings=settings,
        db_path=db_path,
        persist=True,
    )
    persisted = result.get("persisted")
    if persisted is None:
        raise HTTPException(status_code=500, detail="Investigation completed without persisted SQLite state.")
    return InvestigationDetailResponse.model_validate(persisted)


@router.post(
    "/plan-query",
    response_model=PlanQueryResponse,
    summary="Execute 2-phase Pydantic v2 Dynamic Plan and Bounded Tool-Use Copilot query",
)
def run_copilot_plan_query(
    req: PlanQueryRequest,
    settings: Settings = Depends(get_app_settings),
) -> PlanQueryResponse:
    result = run_planned_copilot_query(
        question=req.question,
        dataset_id=req.dataset_id,
        record_id=req.record_id,
        max_turns=req.max_turns,
        mode=req.mode,
        settings=settings,
    )
    return PlanQueryResponse.model_validate(result)


@router.get(
    "/{investigation_id}/stream",
    summary="Replay the recorded agent steps of a finished investigation as SSE",
)
def stream_investigation(
    investigation_id: str,
    inv_repo: InvestigationRepository = Depends(get_investigation_repo),
) -> StreamingResponse:
    if not _SAFE_ID_RE.match(investigation_id):
        raise HTTPException(status_code=422, detail="Invalid investigation_id format.")
    inv = inv_repo.get_investigation(investigation_id)
    if inv is None:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")

    def _event_generator() -> Iterator[str]:
        for tr in inv.get("traces", []):
            agent_name = tr["agent_name"]
            step_order = tr["step_order"]
            iteration = tr["iteration"]
            yield _format_sse(
                "agent_started",
                {
                    "investigation_id": investigation_id,
                    "agent_name": agent_name,
                    "step_order": step_order,
                    "iteration": iteration,
                },
            )
            yield _format_sse(
                "agent_completed",
                {
                    "investigation_id": investigation_id,
                    "agent_name": agent_name,
                    "step_order": step_order,
                    "iteration": iteration,
                    "latency_ms": tr["latency_ms"],
                    "token_usage": tr.get("token_usage"),
                },
            )
        yield _format_sse(
            "done",
            {
                "investigation_id": investigation_id,
                "status": inv["status"],
                "grounding_verified": inv["grounding_verified"],
                "recommended_action": inv["recommended_action"],
            },
        )

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.patch(
    "/{investigation_id}/disposition",
    response_model=InvestigationDetailResponse,
    summary="Update human-in-the-loop analyst disposition with audit log entry",
)
def patch_disposition(
    investigation_id: str,
    req: DispositionRequest,
    inv_repo: InvestigationRepository = Depends(get_investigation_repo),
) -> InvestigationDetailResponse:
    if not _SAFE_ID_RE.match(investigation_id):
        raise HTTPException(status_code=422, detail="Invalid investigation_id format.")
    try:
        updated = inv_repo.update_analyst_disposition(
            investigation_id,
            disposition=req.disposition.value,
            notes=req.notes,
            actor=req.actor,
            expected_updated_at=req.expected_updated_at,
        )
    except StaleInvestigationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
    return InvestigationDetailResponse.model_validate(updated)
