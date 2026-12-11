"""Ontology-isolated subgraph and deterministic graph-pattern endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from api.dependencies import build_adapter_registry, get_app_settings, verify_optional_api_key
from core.config import Settings
from domain.contracts import GraphSubgraphPayload
from domain.enums import DatasetId
from graph.pattern_detector import PatternDetectionReport, detect_graph_patterns

router = APIRouter(
    tags=["graph"],
    dependencies=[Depends(verify_optional_api_key)],
)


@router.get(
    "/graph/{dataset_id}/{record_id}",
    response_model=GraphSubgraphPayload,
    summary="Extract ontology-specific bounded k-hop causal subgraph",
)
def get_record_subgraph(
    dataset_id: DatasetId,
    record_id: str,
    hops: int = Query(default=2, ge=1, le=3),
    max_nodes: int = Query(default=120, ge=1, le=200),
    settings: Settings = Depends(get_app_settings),
) -> GraphSubgraphPayload:
    adapter = build_adapter_registry(settings).get(dataset_id)
    try:
        return adapter.extract_subgraph(record_id, hops=hops, max_nodes=max_nodes)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/patterns/{dataset_id}/{record_id}",
    response_model=PatternDetectionReport,
    summary="Detect deterministic AML structural graph patterns inside bounded subgraph",
)
def get_record_patterns(
    dataset_id: DatasetId,
    record_id: str,
    hops: int = Query(default=2, ge=1, le=3),
    max_nodes: int = Query(default=150, ge=1, le=200),
    settings: Settings = Depends(get_app_settings),
) -> PatternDetectionReport:
    adapter = build_adapter_registry(settings).get(dataset_id)
    try:
        subgraph = adapter.extract_subgraph(record_id, hops=hops, max_nodes=max_nodes)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return detect_graph_patterns(subgraph, settings=settings)
