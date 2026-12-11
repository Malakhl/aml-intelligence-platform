"""LangGraph four-agent AML investigation state machine and persistence orchestrator."""

from __future__ import annotations

import uuid
from functools import partial
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.nodes.compliance_agent import compliance_agent_node
from agents.nodes.explainability_agent import explainability_agent_node
from agents.nodes.supervisor_narrator_agent import supervisor_narrator_agent_node
from agents.nodes.triage_agent import triage_agent_node
from agents.providers.base import BaseLLMProvider
from agents.providers.factory import create_llm_provider
from agents.state import InvestigationState
from core.config import Settings, get_settings
from core.exceptions import ProviderConfigError
from core.logging import get_logger
from domain.contracts import CanonicalRiskAssessment
from domain.enums import ExecutionMode, LLMProviderKind
from graph.pattern_detector import PatternDetectionReport, detect_graph_patterns
from storage.repositories import InvestigationRepository
from storage.sqlite_db import initialize_database

logger = get_logger(__name__)


RETRY_ROUTES: dict[str, tuple[str, ...]] = {
    # The evidence fan-out is joined before compliance, so an upstream retry re-runs both branches.
    "triage_agent": ("retry_triage", "retry_explainability"),
    "explainability_agent": ("retry_triage", "retry_explainability"),
    "compliance_agent": ("retry_compliance",),
    "supervisor_narrator_agent": ("retry_narrator",),
}


def _grounding_router(state: InvestigationState) -> str | list[str]:
    """Route to the responsible agent for one bounded revision (retry_count < 1)."""
    if state.get("grounding_passed", False):
        return "complete"
    if int(state.get("retry_count", 0)) >= 1 or not state.get("retry_pending", False):
        return "complete"
    return list(RETRY_ROUTES.get(str(state.get("retry_target") or ""), ("retry_compliance",)))


def build_investigation_graph(
    *,
    provider: BaseLLMProvider,
    checkpointer: MemorySaver | None = None,
):
    """Compile the parallel fan-out / conditional retry 4-agent LangGraph StateGraph."""
    builder = StateGraph(InvestigationState)
    builder.add_node("triage_agent", partial(triage_agent_node, provider=provider))
    builder.add_node("explainability_agent", partial(explainability_agent_node, provider=provider))
    builder.add_node("compliance_agent", partial(compliance_agent_node, provider=provider))
    builder.add_node("supervisor_narrator_agent", partial(supervisor_narrator_agent_node, provider=provider))

    # Parallel independent evidence synthesis (Triage + SHAP Explainability)
    builder.add_edge(START, "triage_agent")
    builder.add_edge(START, "explainability_agent")
    builder.add_edge(["triage_agent", "explainability_agent"], "compliance_agent")
    builder.add_edge("compliance_agent", "supervisor_narrator_agent")
    builder.add_conditional_edges(
        "supervisor_narrator_agent",
        _grounding_router,
        {
            "retry_triage": "triage_agent",
            "retry_explainability": "explainability_agent",
            "retry_compliance": "compliance_agent",
            "retry_narrator": "supervisor_narrator_agent",
            "complete": END,
        },
    )
    active_saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_saver)


def run_investigation(
    assessment: CanonicalRiskAssessment,
    *,
    investigation_id: str | None = None,
    pattern_report: PatternDetectionReport | None = None,
    typology_rules: dict[str, Any] | None = None,
    provider: BaseLLMProvider | None = None,
    settings: Settings | None = None,
    db_path: Path | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Execute a complete grounded 4-agent investigation and optionally persist to SQLite."""
    active_settings = settings or get_settings()
    rules = typology_rules if typology_rules is not None else active_settings.load_yaml_config("typologies.yaml")
    active_provider = provider if provider is not None else create_llm_provider(active_settings)
    if active_provider.provider_name != LLMProviderKind.DETERMINISTIC.value:
        try:
            provider_ready = bool(active_provider.is_available())
        except Exception:  # Availability probing must never crash the investigation setup.
            provider_ready = False
        if not provider_ready:
            raise ProviderConfigError(
                f"LLM provider '{active_provider.provider_name}' is not available; refusing to start an "
                "investigation that would fail mid-graph. Start the provider endpoint or set "
                "LLM_PROVIDER=deterministic for offline runs."
            )
    active_pattern_report = (
        pattern_report
        if pattern_report is not None
        else detect_graph_patterns(assessment.subgraph, settings=active_settings, typologies_cfg=rules)
    )

    inv_id = investigation_id or f"inv_{assessment.dataset_id.value}_{uuid.uuid4().hex[:12]}"
    exec_mode = (
        ExecutionMode.DETERMINISTIC_FALLBACK.value
        if active_provider.provider_name == LLMProviderKind.DETERMINISTIC.value
        else ExecutionMode.LLM.value
    )
    initial_state: InvestigationState = {
        "investigation_id": inv_id,
        "dataset_id": assessment.dataset_id.value,
        "record_id": assessment.record_id,
        "model_run_id": assessment.model_run_id,
        "execution_mode": exec_mode,
        "assessment": assessment,
        "pattern_report": active_pattern_report,
        "typology_rules": rules,
        "triage_findings": None,
        "explainability_report": None,
        "compliance_assessment": None,
        "final_report": None,
        "verification_result": None,
        "grounding_passed": False,
        "grounding_warnings": [],
        "retry_count": 0,
        "revision_feedback": None,
        "revision_feedback_target": None,
        "retry_target": None,
        "retry_pending": False,
        "reflection_trace": [],
        "traces": [],
    }

    compiled = build_investigation_graph(provider=active_provider)
    final_state = compiled.invoke(
        initial_state,
        config={"configurable": {"thread_id": inv_id}},
    )

    final_report = final_state.get("final_report") or {}
    rec_steps = final_report.get("recommended_next_steps") or []
    rec_action = str(rec_steps[0]["action_code"]) if rec_steps else "MONITOR"
    status = "COMPLETED" if final_state.get("grounding_passed") else "COMPLETED_WITH_WARNINGS"

    result_payload: dict[str, Any] = {
        "investigation_id": inv_id,
        "dataset_id": assessment.dataset_id.value,
        "record_id": assessment.record_id,
        "model_run_id": assessment.model_run_id,
        "execution_mode": exec_mode,
        "provider_name": active_provider.provider_name,
        "status": status,
        "grounding_verified": bool(final_state.get("grounding_passed", False)),
        "grounding_warnings": list(final_state.get("grounding_warnings") or []),
        "retry_count": int(final_state.get("retry_count", 0)),
        "recommended_action": rec_action,
        "final_report": final_report,
        "verification_result": final_state.get("verification_result"),
        "triage_findings": final_state.get("triage_findings"),
        "explainability_report": final_state.get("explainability_report"),
        "compliance_assessment": final_state.get("compliance_assessment"),
        "reflection_trace": list(final_state.get("reflection_trace") or []),
        "traces": list(final_state.get("traces") or []),
    }

    if persist:
        target_db = db_path if db_path is not None else active_settings.resolve_path(active_settings.sqlite_db_path)
        initialize_database(target_db)
        repo = InvestigationRepository(target_db)
        persisted = repo.save_investigation(
            investigation_id=inv_id,
            dataset_id=assessment.dataset_id,
            record_id=assessment.record_id,
            model_run_id=assessment.model_run_id,
            execution_mode=exec_mode,
            status=status,
            grounding_verified=bool(final_state.get("grounding_passed", False)),
            grounding_warnings=list(final_state.get("grounding_warnings") or []),
            recommended_action=rec_action,
            final_report=final_report,
            traces=result_payload["traces"],
        )
        result_payload["persisted"] = persisted

    logger.info(
        "Investigation workflow completed",
        extra={
            "extra_fields": {
                "investigation_id": inv_id,
                "dataset_id": assessment.dataset_id.value,
                "record_id": assessment.record_id,
                "grounding_verified": result_payload["grounding_verified"],
                "retry_count": result_payload["retry_count"],
                "trace_count": len(result_payload["traces"]),
            }
        },
    )
    return result_payload
