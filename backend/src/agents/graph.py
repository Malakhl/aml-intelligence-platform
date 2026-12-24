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
from agents.providers.deterministic import DeterministicLLMProvider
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


def _report_source(
    traces: list[dict[str, Any]], *, default_provider: str, llm_requested: bool
) -> tuple[str, list[str], bool]:
    """Return the execution mode, providers, and fallback flag of the official report.

    Only the last trace of each agent counts, because a retry replaces that agent's earlier work.
    """
    latest: dict[str, dict[str, Any]] = {}
    for trace in traces:
        usage = trace.get("token_usage")
        if isinstance(usage, dict):
            latest[str(trace.get("agent_name"))] = usage
    providers: list[str] = []
    for usage in latest.values():
        name = usage.get("actual_provider") or usage.get("provider")
        if isinstance(name, str) and name and name not in providers:
            providers.append(name)
    providers = providers or [default_provider]

    if LLMProviderKind.DETERMINISTIC.value not in providers:
        mode = ExecutionMode.LLM
    elif len(providers) > 1:
        mode = ExecutionMode.MIXED
    elif llm_requested:
        mode = ExecutionMode.DETERMINISTIC_FALLBACK
    else:
        mode = ExecutionMode.DETERMINISTIC
    fallback_used = any(usage.get("deterministic_fallback") is True for usage in latest.values())
    return mode.value, providers, fallback_used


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
    narrative_enabled: bool = False,
):
    """Compile the parallel fan-out / conditional retry 4-agent LangGraph StateGraph.

    With `narrative_enabled`, only the Supervisor may call the LLM.
    """
    evidence_provider = DeterministicLLMProvider() if narrative_enabled else provider
    builder = StateGraph(InvestigationState)
    builder.add_node("triage_agent", partial(triage_agent_node, provider=evidence_provider))
    builder.add_node("explainability_agent", partial(explainability_agent_node, provider=evidence_provider))
    builder.add_node("compliance_agent", partial(compliance_agent_node, provider=evidence_provider))
    builder.add_node(
        "supervisor_narrator_agent",
        partial(
            supervisor_narrator_agent_node, provider=provider, narrative_enabled=narrative_enabled
        ),
    )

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
    requested_provider_name = getattr(
        active_provider, "requested_provider_name", active_provider.provider_name
    )
    provider_ready = True
    if active_provider.provider_name != LLMProviderKind.DETERMINISTIC.value:
        try:
            provider_ready = bool(active_provider.is_available())
        except Exception:  # Availability probing must never crash the investigation setup.
            provider_ready = False

    def _provider_guard_error() -> ProviderConfigError:
        return ProviderConfigError(
            f"LLM provider '{active_provider.provider_name}' is not available; refusing to start an "
            "investigation that would fail mid-graph. Start the provider endpoint or set "
            "LLM_PROVIDER=deterministic for offline runs."
        )

    react_analysis = None
    pattern_agent_fallback_reason: str | None = None
    if pattern_report is not None:
        if not provider_ready:
            raise _provider_guard_error()
        active_pattern_report = pattern_report
    elif active_settings.pattern_agent_mode == "react":
        if provider_ready:
            # Optional ReAct Pattern Detector. It only replaces the pattern evidence source;
            # the LangGraph state contract and the four downstream agents stay unchanged.
            from agents.pattern_react_agent import run_pattern_react_agent

            react_analysis = run_pattern_react_agent(
                assessment.dataset_id.value,
                assessment.record_id,
                settings=active_settings,
                provider=active_provider,
            )
            active_pattern_report = react_analysis.pattern_report
            if react_analysis.deterministic_fallback_used:
                # The ReAct loop fell back after it started (provider error or malformed
                # response). Record the reason and make the effective provider honest.
                pattern_agent_fallback_reason = react_analysis.fallback_reason
                if active_provider.provider_name != LLMProviderKind.DETERMINISTIC.value:
                    active_provider = DeterministicLLMProvider()
        elif active_settings.pattern_agent_deterministic_fallback:
            # The configured ReAct agent cannot reach its provider, and deterministic
            # fallback is enabled. Use the deterministic detector and record it honestly;
            # the ReAct loop is not claimed to have run.
            from agents.pattern_react_agent import build_pattern_fallback_from_report

            reason = (
                f"LLM provider '{active_provider.provider_name}' is unavailable before "
                "the investigation started"
            )
            active_pattern_report = detect_graph_patterns(
                assessment.subgraph, settings=active_settings, typologies_cfg=rules
            )
            react_analysis = build_pattern_fallback_from_report(
                active_pattern_report,
                dataset_id=assessment.dataset_id.value,
                record_id=assessment.record_id,
                provider=active_provider,
                reason=reason,
                typology_rules=rules,
            )
            pattern_agent_fallback_reason = reason
            # The four LLM agent nodes cannot call an unavailable provider, so the
            # investigation continues with the deterministic provider.
            active_provider = DeterministicLLMProvider()
        else:
            raise _provider_guard_error()
    else:
        if not provider_ready:
            raise _provider_guard_error()
        active_pattern_report = detect_graph_patterns(
            assessment.subgraph, settings=active_settings, typologies_cfg=rules
        )

    inv_id = investigation_id or f"inv_{assessment.dataset_id.value}_{uuid.uuid4().hex[:12]}"
    # Without an LLM there is nothing to write, so the workflow stays exactly as it was.
    narrative_enabled = (
        active_settings.llm_narrative_enabled
        and active_provider.provider_name != LLMProviderKind.DETERMINISTIC.value
    )
    # With the narrative setting on, the official report never asks for an LLM.
    report_requested_provider = (
        LLMProviderKind.DETERMINISTIC.value
        if active_settings.llm_narrative_enabled
        else requested_provider_name
    )
    report_source = partial(
        _report_source,
        default_provider=(
            LLMProviderKind.DETERMINISTIC.value
            if narrative_enabled
            else active_provider.provider_name
        ),
        llm_requested=report_requested_provider != LLMProviderKind.DETERMINISTIC.value,
    )
    exec_mode, _, _ = report_source([])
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

    compiled = build_investigation_graph(
        provider=active_provider, narrative_enabled=narrative_enabled
    )
    final_state = compiled.invoke(
        initial_state,
        config={"configurable": {"thread_id": inv_id}},
    )

    final_report = final_state.get("final_report") or {}
    traces = list(final_state.get("traces") or [])
    exec_mode, report_providers, report_fallback_used = report_source(traces)
    actual_provider_name = ",".join(report_providers)
    deterministic_fallback_used = bool(
        pattern_agent_fallback_reason is not None
        or report_fallback_used
        or requested_provider_name != active_provider.provider_name
    )
    rec_steps = final_report.get("recommended_next_steps") or []
    rec_action = str(rec_steps[0]["action_code"]) if rec_steps else "MONITOR"
    reflections = list(final_state.get("reflection_trace") or [])
    report_replaced = bool(reflections and reflections[-1].get("replaced_by_verified_report"))
    status = (
        "COMPLETED"
        if final_state.get("grounding_passed") and not report_replaced
        else "COMPLETED_WITH_WARNINGS"
    )

    pattern_analysis_payload = (
        react_analysis.model_dump(mode="json") if react_analysis is not None else None
    )
    result_payload: dict[str, Any] = {
        "investigation_id": inv_id,
        "dataset_id": assessment.dataset_id.value,
        "record_id": assessment.record_id,
        "model_run_id": assessment.model_run_id,
        "execution_mode": exec_mode,
        "provider_name": active_provider.provider_name,
        "requested_provider": report_requested_provider,
        "actual_provider": actual_provider_name,
        "actual_providers": report_providers,
        "deterministic_fallback_used": deterministic_fallback_used,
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
        "traces": traces,
    }
    # Record which pattern path ran. A new ReAct run (including its deterministic
    # fallback) is "react"; a plain detector run is "deterministic".
    pattern_agent_mode = "react" if react_analysis is not None else "deterministic"
    result_payload["pattern_agent_mode"] = pattern_agent_mode
    if react_analysis is not None:
        result_payload["pattern_analysis"] = pattern_analysis_payload
        if pattern_agent_fallback_reason is not None:
            result_payload["pattern_agent_fallback_reason"] = pattern_agent_fallback_reason

    narrative = final_state.get("narrative")
    if narrative is not None:
        # Rejected text is stored for audit only and is never returned to a caller.
        result_payload["narrative"] = {
            key: value for key, value in narrative.items() if key != "rejected_drafts"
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
            pattern_agent_mode=pattern_agent_mode,
            pattern_analysis=pattern_analysis_payload,
            pattern_agent_fallback_reason=pattern_agent_fallback_reason,
            requested_provider=report_requested_provider,
            actual_provider=actual_provider_name,
            deterministic_fallback_used=deterministic_fallback_used,
            narrative=narrative,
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
