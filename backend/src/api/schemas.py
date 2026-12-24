"""Pydantic v2 request, response, and RFC 7807 error schemas for `/api/v1`."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from agents.planner_copilot import InvestigationPlan, PlanExecutionTraceItem
from domain.contracts import (
    CanonicalRiskAssessment,
    GraphSubgraphPayload,
    StrictBaseModel,
)
from domain.enums import DatasetId, DispositionStatus, GraphOntology, RiskTier
from graph.pattern_detector import PatternDetectionReport
from reporting.sar_exporter import StructuredSarReport


class ProblemDetail(StrictBaseModel):
    """RFC 7807 standardized error payload returned across all error handlers."""

    type: str
    title: str
    status: int
    detail: str
    request_id: str


class DependencyStatus(StrictBaseModel):
    """Status snapshot for a backing service or subsystem."""

    status: str
    detail: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(StrictBaseModel):
    """Liveness & readiness response from `GET /api/v1/health`."""

    status: Literal["ok", "degraded"]
    app_env: str
    llm_provider: str
    dependencies: dict[str, DependencyStatus]


class DatasetMetadataResponse(StrictBaseModel):
    """Dataset inventory metadata combining `config/datasets.yaml` and SQLite registry."""

    dataset_id: DatasetId
    graph_ontology: GraphOntology
    prediction_unit: str
    operational_mode: str
    train_cutoff: int
    val_cutoff: int
    test_start_step: int
    label_semantics_disclaimer: str
    ingested: bool
    raw_record_count: int | None = None
    file_sha256: str | None = None
    ingested_at: str | None = None
    scored_counts_by_tier: dict[str, int] = Field(default_factory=dict)


class IngestRequest(StrictBaseModel):
    """Background ingestion job configuration."""

    profile: Literal["dev_window", "test_plus_alerts", "full"] | None = None
    dry_run: bool = False
    skip_neo4j: bool = True
    paysim_filename: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.\-]+$")


class JobStatusResponse(StrictBaseModel):
    """Asynchronous background ingestion job state."""

    job_id: str
    dataset_id: DatasetId
    status: Literal["queued", "running", "completed", "failed"]
    dry_run: bool
    created_at: str
    updated_at: str
    result: dict[str, Any] | None = None
    error: str | None = None


class ModelRunSummary(StrictBaseModel):
    """Summary metadata & metrics for one trained model or baseline run."""

    run_id: str
    mlflow_run_id: str | None = None
    dataset_id: DatasetId
    feature_track: str
    model_family: str
    val_pr_auc: float | None = None
    test_pr_auc: float | None = None
    test_roc_auc: float | None = None
    test_brier_score: float | None = None
    shap_max_additivity_error: float | None = None
    unknown_excluded_counts: dict[str, int] = Field(default_factory=dict)
    created_at: str | None = None


class ModelEvaluationDetail(StrictBaseModel):
    """Detailed evaluation packet including calibration, per-step drift, and global SHAP."""

    run_id: str
    mlflow_run_id: str | None = None
    dataset_id: DatasetId
    feature_track: str
    model_family: str
    params: dict[str, Any] = Field(default_factory=dict)
    feature_names: list[str] = Field(default_factory=list)
    val_metrics: dict[str, Any] = Field(default_factory=dict)
    test_metrics: dict[str, Any] = Field(default_factory=dict)
    per_step_drift: list[dict[str, Any]] = Field(default_factory=list)
    global_shap: dict[str, Any] | None = None
    unknown_excluded_counts: dict[str, int] = Field(default_factory=dict)


class AlertQueueItem(StrictBaseModel):
    """Single prioritized alert queue item strictly containing ZERO ground-truth labels."""

    dataset_id: DatasetId
    record_id: str
    split: str
    temporal_index: int
    entity_focus_label: str
    model_run_id: str
    feature_track: str
    raw_probability: float
    calibrated_probability: float
    risk_score: float
    risk_tier: RiskTier
    graph_contrib_ratio: float
    top_attributions: list[dict[str, Any]]
    scored_at: str


class PaginatedAlertsResponse(StrictBaseModel):
    """Paginated alert triage queue."""

    dataset_id: DatasetId
    total: int
    page: int
    page_size: int
    sort_by: str
    sort_order: str
    items: list[AlertQueueItem]


class AnalyzeRequest(StrictBaseModel):
    """Request for Common Transaction-Analysis Interface scoring + SHAP + subgraph."""

    dataset_id: DatasetId
    record_id: str = Field(min_length=1)
    feature_track: str | None = None
    hops: int = Field(default=2, ge=1, le=3)
    max_nodes: int = Field(default=120, ge=10, le=200)
    top_k: int = Field(default=10, ge=1, le=50)


class InvestigationSummaryItem(StrictBaseModel):
    """Concise persisted investigation overview item."""

    investigation_id: str
    dataset_id: DatasetId
    record_id: str
    model_run_id: str
    execution_mode: str
    status: str
    grounding_verified: bool
    grounding_warnings: list[str]
    recommended_action: str
    analyst_disposition: str | None = None
    analyst_notes: str | None = None
    pattern_agent_mode: str | None = None
    created_at: str
    updated_at: str


class InvestigationTraceItem(StrictBaseModel):
    """Ordered single-agent trace entry inside an investigation."""

    trace_id: str
    investigation_id: str
    step_order: int
    agent_name: str
    iteration: int
    input_digest: dict[str, Any]
    output_payload: dict[str, Any]
    latency_ms: float
    token_usage: dict[str, Any] | None = None
    created_at: str


class InvestigationDetailResponse(InvestigationSummaryItem):
    """Full persisted investigation payload with final report & execution traces."""

    final_report: dict[str, Any]
    reflection_trace: list[dict[str, Any]] = Field(default_factory=list)
    traces: list[InvestigationTraceItem] = Field(default_factory=list)
    pattern_analysis: dict[str, Any] | None = None
    pattern_agent_fallback_reason: str | None = None
    requested_provider: str | None = None
    actual_provider: str | None = None
    deterministic_fallback_used: bool | None = None
    narrative: dict[str, Any] | None = None


class PaginatedInvestigationsResponse(StrictBaseModel):
    """Paginated list of investigations."""

    total: int
    page: int
    page_size: int
    items: list[InvestigationSummaryItem]


class CaseDetailResponse(StrictBaseModel):
    """Full forensic case packet combining score, SHAP, subgraph, patterns, and latest investigation."""

    dataset_id: DatasetId
    record_id: str
    assessment: CanonicalRiskAssessment
    pattern_report: PatternDetectionReport
    latest_investigation: InvestigationDetailResponse | None = None


class InvestigationRunRequest(StrictBaseModel):
    """Parameters to launch the 4-agent LangGraph investigation workflow."""

    mode: Literal["auto", "deterministic"] = "auto"
    feature_track: str | None = None
    hops: int = Field(default=2, ge=1, le=3)
    max_nodes: int = Field(default=120, ge=10, le=200)


class PlanQueryRequest(StrictBaseModel):
    """Dynamic Pydantic v2 Planner + Bounded Tool-Use Copilot request."""

    question: str = Field(min_length=3, max_length=2000)
    dataset_id: DatasetId
    record_id: str = Field(min_length=1, max_length=256)
    max_turns: int = Field(default=5, ge=1, le=10)
    mode: Literal["auto", "deterministic"] = "auto"


class PlanQueryResponse(StrictBaseModel):
    """Dynamic Planner plan, bounded step execution traces, tool outputs, and grounded answer."""

    question: str
    dataset_id: DatasetId
    record_id: str
    max_turns: int
    turns_executed: int
    halted_by_max_turns: bool
    halted_on_error: bool
    stop_reason: str
    execution_mode: str
    plan: InvestigationPlan
    step_traces: list[PlanExecutionTraceItem]
    tool_outputs: dict[str, Any]
    tool_schemas: list[dict[str, Any]]
    grounded_answer: str


class DispositionRequest(StrictBaseModel):
    """Human-in-the-loop analyst disposition update payload."""

    disposition: DispositionStatus
    notes: str = Field(default="", max_length=4000)
    actor: str = Field(default="analyst", min_length=1, max_length=120)
    expected_updated_at: str | None = Field(default=None, max_length=64)


class SarReportListItem(StrictBaseModel):
    """Listed SAR report summary derived from persisted investigations."""

    report_id: str
    investigation_id: str
    dataset_id: DatasetId
    record_id: str
    recommended_action: str
    grounding_verified: bool
    analyst_disposition: str
    available_formats: list[Literal["json", "html", "pdf"]] = ["json", "html", "pdf"]
    created_at: str
    updated_at: str


class PaginatedReportsResponse(StrictBaseModel):
    """Paginated available SAR reports list."""

    total: int
    page: int
    page_size: int
    items: list[SarReportListItem]


__all__ = [
    "AlertQueueItem",
    "AnalyzeRequest",
    "CaseDetailResponse",
    "DatasetMetadataResponse",
    "DependencyStatus",
    "DispositionRequest",
    "GraphSubgraphPayload",
    "HealthResponse",
    "IngestRequest",
    "InvestigationDetailResponse",
    "InvestigationRunRequest",
    "InvestigationSummaryItem",
    "JobStatusResponse",
    "ModelEvaluationDetail",
    "ModelRunSummary",
    "PaginatedAlertsResponse",
    "PaginatedInvestigationsResponse",
    "PaginatedReportsResponse",
    "PlanQueryRequest",
    "PlanQueryResponse",
    "ProblemDetail",
    "SarReportListItem",
    "StructuredSarReport",
]
