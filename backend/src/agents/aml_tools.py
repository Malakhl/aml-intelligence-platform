"""Closed read-only & bounded AML operational tool functions shared by MCP and Planner Copilot."""

from __future__ import annotations

import inspect
import json
import uuid
from collections.abc import Callable, Mapping
from typing import Any, get_type_hints

from pydantic import TypeAdapter

from agents.evidence_review import build_reference_case, review_report, with_review
from agents.graph import run_investigation
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.factory import create_llm_provider
from agents.rubric_evaluator import evaluate_sar_rubric
from core.config import Settings
from core.exceptions import ConfigurationError, DataLeakageError
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from domain.adapters import AdapterRegistry
from domain.contracts import CanonicalRiskAssessment, GraphSubgraphPayload
from domain.enums import DatasetId
from graph.neo4j_client import Neo4jClient, Neo4jConnectionError
from graph.neo4j_schema import extract_bounded_neo4j_subgraph
from graph.networkx_builder import compute_subgraph_networkx_metrics
from agents.verifier import (
    compute_report_hash,
    expected_disposition_for_assessment,
    verify_investigation_report,
)
from graph.pattern_detector import detect_graph_patterns
from ml.scoring import score_single_record_to_assessment
from storage.repositories import InvestigationRepository, ScoreRepository
from storage.sqlite_db import initialize_database

_FORBIDDEN_TRUTH_KEYS: frozenset[str] = frozenset(
    {"isFraud", "isFlaggedFraud", "proxy_ground_truth", "class", "raw_class"}
)


def assert_sanitized_output(payload: Any, *, context: str) -> Any:
    """Recursively ensure no ground-truth label keys leak inside tool or resource responses."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k) in _FORBIDDEN_TRUTH_KEYS:
                raise DataLeakageError(
                    f"Forbidden ground-truth key '{k}' detected in sanitized output ({context})."
                )
            assert_sanitized_output(v, context=f"{context}.{k}")
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            assert_sanitized_output(item, context=f"{context}[{idx}]")
    return payload


def _resolve_settings(settings: Settings | None = None) -> Settings:
    """Resolve fresh environment Settings unless an explicit Settings object was injected."""
    return settings if settings is not None else Settings()


def _parse_dataset_id(dataset_id: str) -> DatasetId:
    try:
        return DatasetId(str(dataset_id).strip().lower())
    except ValueError as exc:
        raise ConfigurationError(
            f"Unsupported dataset_id '{dataset_id}'. Expected 'paysim' or 'elliptic'."
        ) from exc


def _default_feature_track(dataset_id: DatasetId) -> str:
    return "paysim_pre_tx_causal" if dataset_id == DatasetId.PAYSIM else "elliptic_full_causal"


def _build_registry(settings: Settings) -> AdapterRegistry:
    raw_base = settings.resolve_path(settings.data_raw_dir)
    proc_base = settings.resolve_path(settings.data_processed_dir)
    art_base = settings.resolve_path(settings.data_artifacts_dir)
    db_path = settings.resolve_path(settings.sqlite_db_path)

    datasets_cfg = settings.load_yaml_config("datasets.yaml")
    registry = AdapterRegistry()
    registry.register(
        PaySimAdapter(
            settings=settings,
            datasets_cfg=datasets_cfg,
            paysim_dir=raw_base / "paysim",
            processed_dir=proc_base / "paysim",
            db_path=db_path,
            artifacts_dir=art_base,
        )
    )
    registry.register(
        EllipticAdapter(
            settings=settings,
            datasets_cfg=datasets_cfg,
            elliptic_dir=raw_base / "elliptic",
            processed_dir=proc_base / "elliptic",
            db_path=db_path,
            artifacts_dir=art_base,
        )
    )
    return registry


def _extract_subgraph_neo4j_or_splits(
    ds_id: DatasetId,
    record_id: str,
    active: Settings,
    *,
    hops: int = 2,
    max_nodes: int = 120,
) -> tuple[GraphSubgraphPayload, str]:
    """Prefer bounded parameterized Neo4j lookup (<50ms indexed), falling back to causal Parquet splits."""
    if active.neo4j_user and active.neo4j_password:
        try:
            with Neo4jClient(
                active,
                connection_timeout=1.5,
                max_transaction_retry_time=1.5,
            ) as client:
                subgraph = extract_bounded_neo4j_subgraph(
                    client,
                    ds_id,
                    str(record_id),
                    hops=int(hops),
                    max_nodes=int(max_nodes),
                )
                if subgraph is not None:
                    return subgraph, "neo4j"
        except (Neo4jConnectionError, ConfigurationError):
            pass

    adapter = _build_registry(active).get(ds_id)
    return adapter.extract_subgraph(str(record_id), hops=int(hops), max_nodes=int(max_nodes)), "causal_parquet_splits"


def _score_case_with_track(
    ds_id: DatasetId,
    record_id: str,
    settings: Settings,
    *,
    hops: int = 2,
    max_nodes: int = 120,
    top_k: int = 10,
) -> CanonicalRiskAssessment:
    db_path = settings.resolve_path(settings.sqlite_db_path)
    feature_track = _default_feature_track(ds_id)
    run_id: str | None = None
    if db_path.is_file():
        scored_meta = ScoreRepository(db_path).get_scored_record(ds_id, record_id)
        if scored_meta is not None:
            feature_track = str(scored_meta.get("feature_track") or feature_track)
            run_id = str(scored_meta.get("model_run_id")) if scored_meta.get("model_run_id") else None

    proc_dir = settings.resolve_path(settings.data_processed_dir) / ds_id.value
    art_dir = settings.resolve_path(settings.data_artifacts_dir)

    def _fast_subgraph(rid: str, h: int, m: int) -> GraphSubgraphPayload:
        sub, _ = _extract_subgraph_neo4j_or_splits(ds_id, rid, settings, hops=h, max_nodes=m)
        return sub

    try:
        return score_single_record_to_assessment(
            ds_id,
            record_id,
            feature_track,
            processed_dataset_dir=proc_dir,
            extract_subgraph_fn=_fast_subgraph,
            artifacts_dir=art_dir,
            run_id=run_id,
            hops=hops,
            max_nodes=max_nodes,
            top_k=top_k,
            settings=settings,
        )
    except ConfigurationError:
        return score_single_record_to_assessment(
            ds_id,
            record_id,
            _default_feature_track(ds_id),
            processed_dataset_dir=proc_dir,
            extract_subgraph_fn=_fast_subgraph,
            artifacts_dir=art_dir,
            hops=hops,
            max_nodes=max_nodes,
            top_k=top_k,
            settings=settings,
        )


def get_case_subgraph(
    dataset_id: str,
    record_id: str,
    hops: int = 2,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Retrieve bounded k-hop case subgraph and NetworkX metrics (hops 1..3, default 2) for PaySim/Elliptic. No ground-truth labels."""
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    if not (1 <= int(hops) <= 3):
        raise ConfigurationError(f"hops must be within [1, 3], got {hops}.")

    subgraph, graph_source = _extract_subgraph_neo4j_or_splits(
        ds_id,
        str(record_id),
        active,
        hops=int(hops),
        max_nodes=120,
    )

    nx_metrics = subgraph.networkx_metrics or compute_subgraph_networkx_metrics(subgraph)
    result = {
        **subgraph.model_dump(mode="json"),
        "graph_source": graph_source,
        "networkx_metrics": nx_metrics.model_dump(mode="json"),
    }
    return assert_sanitized_output(result, context="get_case_subgraph")


def detect_aml_patterns(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run deterministic 6-pattern detector on the case neighborhood.

    Returns patterns_detected, pattern_counts, rule strengths, and disclaimers.
    """
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    subgraph, _ = _extract_subgraph_neo4j_or_splits(ds_id, str(record_id), active, hops=2, max_nodes=150)
    rules = active.load_yaml_config("typologies.yaml")
    report = detect_graph_patterns(subgraph, settings=active, typologies_cfg=rules)
    return assert_sanitized_output(report.model_dump(mode="json"), context="detect_aml_patterns")


def get_shap_explanation(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Retrieve calibrated risk score, risk tier, and top TreeSHAP attributions. Returns contributions and disclaimers."""
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    assessment = _score_case_with_track(ds_id, str(record_id), active, hops=2, max_nodes=120, top_k=10)
    graph_ratio = round(float(assessment.graph_contribution_ratio), 6)
    result = {
        "dataset_id": assessment.dataset_id.value,
        "record_id": assessment.record_id,
        "entity_focus_label": assessment.entity_focus_label,
        "graph_ontology": assessment.graph_ontology.value,
        "temporal_index": assessment.temporal_index,
        "model_run_id": assessment.model_run_id,
        "raw_probability": assessment.raw_probability,
        "calibrated_probability": assessment.calibrated_probability,
        "risk_score": assessment.risk_score,
        "risk_tier": assessment.risk_tier.value,
        "shap_base_value": assessment.shap_base_value,
        "graph_contribution_ratio": graph_ratio,
        "tabular_contribution_ratio": round(max(0.0, 1.0 - graph_ratio), 6),
        "top_attributions": [a.model_dump(mode="json") for a in assessment.top_attributions],
        "anonymized_feature_caveat": (
            "Elliptic features feat_2..feat_166 are proprietary anonymized metrics; meanings beyond indices are omitted."
            if ds_id == DatasetId.ELLIPTIC
            else None
        ),
        "label_semantics_disclaimer": assessment.label_semantics_disclaimer,
    }
    return assert_sanitized_output(result, context="get_shap_explanation")


def get_typology_rules(
    dataset_id: str | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Read configured AML typology prerequisites, disposition policy thresholds, and pattern rules.

    Args:
        dataset_id: Optional filter ("paysim" or "elliptic"). Pass None to return all configured typologies.

    Returns:
        Sanitized configuration dictionary from `config/typologies.yaml`.
    """
    active = _resolve_settings(settings)
    cfg = active.load_yaml_config("typologies.yaml")
    raw_typologies = dict(cfg.get("typologies") or {})
    if dataset_id is not None and str(dataset_id).strip():
        ds_id = _parse_dataset_id(dataset_id)
        filtered = {
            k: v for k, v in raw_typologies.items() if str(v.get("dataset_id")) == ds_id.value
        }
    else:
        filtered = raw_typologies

    result = {
        "dataset_filter": dataset_id,
        "typologies": filtered,
        "disposition_policy": dict(cfg.get("disposition_policy") or {}),
        "pattern_disclaimer": str((cfg.get("pattern_detection") or {}).get("disclaimer") or ""),
    }
    return assert_sanitized_output(result, context="get_typology_rules")


def _derive_recommended_action(
    report: Mapping[str, Any] | None,
    *,
    assessment: Any,
    typology_rules: Mapping[str, Any],
) -> str | None:
    """Derive the SAR disposition from the validated report, then deterministic policy."""
    if isinstance(report, Mapping):
        steps = report.get("recommended_next_steps") or []
        if isinstance(steps, list) and steps:
            first = steps[0]
            if isinstance(first, Mapping):
                action = str(first.get("action_code") or "").strip()
                if action:
                    return action
    if assessment is not None:
        return expected_disposition_for_assessment(assessment, dict(typology_rules))
    return None


def _derive_react_execution_metadata(
    react_result: Any,
    *,
    dataset_id: str,
    record_id: str,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive retry count, reflection trace, and persistence traces from SarReActResult."""
    validation_events: list[dict[str, Any]] = []
    persistence_traces: list[dict[str, Any]] = []
    raw_binding = getattr(react_result, "validation_binding", None)
    binding = raw_binding if isinstance(raw_binding, Mapping) else {}

    for idx, step in enumerate(getattr(react_result, "execution_trace", None) or [], start=1):
        if not isinstance(step, Mapping):
            continue
        iteration = step.get("iteration")
        step_source = str(step.get("validation_source") or step.get("source") or "")
        step_reflections: list[dict[str, Any]] = []
        for call in step.get("tool_calls") or []:
            if not isinstance(call, Mapping):
                continue
            if str(call.get("tool_name") or "") != "validate_investigation_report":
                continue
            observation = call.get("observation")
            obs = observation if isinstance(observation, Mapping) else {}
            source = str(obs.get("validation_source") or step_source or "llm_tool")
            passed = bool(obs.get("passed"))
            executed = obs.get("executed", True) is not False
            event = {
                "event": "validation",
                "iteration": iteration,
                "tool_name": "validate_investigation_report",
                "validation_source": source,
                "executed": executed,
                "report_hash": obs.get("report_hash") or step.get("report_hash"),
                "dataset_id": obs.get("dataset_id") or step.get("dataset_id") or dataset_id,
                "record_id": obs.get("record_id") or step.get("record_id") or record_id,
                "passed": passed,
                "outcome": "passed" if passed else "failed",
                "revalidation_required": bool(step.get("revalidation_required", False)),
                "revalidation_reason": step.get("revalidation_reason"),
                "warnings": [str(w) for w in (obs.get("warnings") or [])][:5],
                "diagnostics_count": len(obs.get("diagnostics") or []),
            }
            validation_events.append(event)
            step_reflections.append(event)

        output_payload: dict[str, Any] = {
            "decision_summary": step.get("decision_summary"),
            "tool_calls": step.get("tool_calls") or [],
            "assistant_content": step.get("assistant_content"),
            "validation_source": step_source or None,
            "report_hash": step.get("report_hash"),
            "validation_outcome": step.get("validation_outcome"),
            "revalidation_required": step.get("revalidation_required"),
            "revalidation_reason": step.get("revalidation_reason"),
        }
        if step_reflections:
            output_payload["reflection_entry"] = step_reflections[-1]
        iteration_value = (
            int(iteration)
            if isinstance(iteration, (int, float)) and int(iteration) >= 1
            else idx
        )
        persistence_traces.append(
            {
                "agent_name": (
                    "post_loop_validation"
                    if step_source == "post_loop_validation"
                    else "sar_react_agent"
                ),
                "iteration": iteration_value,
                "input_digest": {"dataset_id": dataset_id, "record_id": record_id},
                "output_payload": output_payload,
                "latency_ms": 0.0,
                "token_usage": None,
            }
        )

    if not validation_events:
        validation = (
            react_result.validation_result
            if isinstance(getattr(react_result, "validation_result", None), Mapping)
            else None
        )
        raw_validation = validation if isinstance(validation, Mapping) else {}
        if validation is not None or binding:
            source = str(
                raw_validation.get("validation_source")
                or binding.get("source")
                or "not_validated"
            )
            passed = bool(raw_validation.get("passed", binding.get("passed", False)))
            outcome = str(
                binding.get("outcome")
                or (
                    "passed"
                    if passed
                    else ("failed" if validation is not None else "not_validated")
                )
            )
            iterations = int(getattr(react_result, "iterations", 0) or 0)
            event = {
                "event": "validation",
                "iteration": max(iterations, 1),
                "tool_name": "validate_investigation_report",
                "validation_source": source,
                "executed": validation is not None,
                "report_hash": raw_validation.get("report_hash") or binding.get("report_hash"),
                "dataset_id": binding.get("dataset_id") or dataset_id,
                "record_id": binding.get("record_id") or record_id,
                "passed": passed,
                "outcome": outcome,
                "revalidation_required": bool(binding.get("revalidation_required", False)),
                "revalidation_reason": binding.get("revalidation_reason"),
                "warnings": [str(w) for w in (raw_validation.get("warnings") or [])][:5],
                "diagnostics_count": len(raw_validation.get("diagnostics") or []),
            }
            validation_events.append(event)
            persistence_traces.append(
                {
                    "agent_name": (
                        "deterministic_fallback"
                        if getattr(react_result, "deterministic_fallback_used", False)
                        else "sar_react_agent"
                    ),
                    "iteration": 1,
                    "input_digest": {"dataset_id": dataset_id, "record_id": record_id},
                    "output_payload": {
                        "decision_summary": getattr(react_result, "decision_summary", None),
                        "reflection_entry": event,
                        "validation_source": source,
                        "report_hash": event["report_hash"],
                        "validation_outcome": outcome,
                        "revalidation_required": event["revalidation_required"],
                        "revalidation_reason": event["revalidation_reason"],
                    },
                    "latency_ms": float(getattr(react_result, "latency_ms", 0.0) or 0.0),
                    "token_usage": None,
                }
            )

    executed_validations = [event for event in validation_events if event.get("executed") is not False]
    retry_count = max(0, len(executed_validations) - 1)
    if binding.get("revalidation_required") is True and retry_count == 0:
        retry_count = 1
    return retry_count, validation_events, persistence_traces


def _unverified_persistence_reason(
    react_result: Any,
    *,
    validated: bool,
) -> str | None:
    """Return a safe reason when the report must not be persisted, else None."""
    report = getattr(react_result, "final_report", None)
    if not validated or not isinstance(report, dict):
        return "report_not_validated"
    binding = getattr(react_result, "validation_binding", None)
    if not isinstance(binding, Mapping):
        return "validation_binding_missing"
    report_hash = binding.get("report_hash")
    if not isinstance(report_hash, str) or not report_hash:
        return "validation_binding_hash_missing"
    if binding.get("passed") is not True or binding.get("outcome") == "failed":
        return "validation_binding_not_passed"
    binding_dataset = str(binding.get("dataset_id") or "")
    binding_record = str(binding.get("record_id") or "")
    if binding_dataset != str(getattr(react_result, "dataset_id", "")) or binding_record != str(
        getattr(react_result, "record_id", "")
    ):
        return "validation_binding_record_mismatch"
    if compute_report_hash(report) != report_hash:
        return "validation_binding_hash_mismatch"
    from agents.sar_react_agent import validation_matches_binding

    if not validation_matches_binding(
        getattr(react_result, "validation_result", None),
        report_hash=report_hash,
        dataset_id=binding_dataset,
        record_id=binding_record,
    ):
        return "validation_result_not_bound"
    return None


def _persist_react_investigation(
    *,
    settings: Settings,
    dataset_id: DatasetId,
    record_id: str,
    investigation_id: str,
    model_run_id: str,
    react_result: Any,
    validated: bool,
    recommended_action: str | None,
    grounding_warnings: list[str],
    traces: list[dict[str, Any]],
) -> tuple[bool, str | None]:
    """Persist a verified ReAct investigation; return honest success plus a safe error code."""
    reason = _unverified_persistence_reason(react_result, validated=validated)
    if reason is not None:
        return False, reason
    final_report = react_result.final_report
    if not isinstance(final_report, dict):
        return False, "report_not_validated"
    try:
        db_path = settings.resolve_path(settings.sqlite_db_path)
        # Idempotent; also adds newer columns to a database created by an older version.
        initialize_database(db_path)
        repo = InvestigationRepository(db_path)
        fallback_used = bool(getattr(react_result, "deterministic_fallback_used", False))
        repo.save_investigation(
            investigation_id=investigation_id,
            dataset_id=dataset_id,
            record_id=record_id,
            model_run_id=model_run_id,
            execution_mode="deterministic_fallback" if fallback_used else "llm",
            status="COMPLETED",
            grounding_verified=True,
            grounding_warnings=list(grounding_warnings),
            recommended_action=str(recommended_action) if recommended_action else "NONE",
            final_report=final_report,
            traces=traces,
            pattern_agent_mode=None,
            pattern_analysis=None,
            pattern_agent_fallback_reason=None,
            requested_provider=getattr(react_result, "requested_provider", None),
            actual_provider=getattr(react_result, "actual_provider", None),
            deterministic_fallback_used=fallback_used,
        )
        return True, None
    except Exception as exc:
        return False, f"persistence_failed:{type(exc).__name__}"


def run_sar_investigation(
    dataset_id: str,
    record_id: str,
    mode: str = "auto",
    *,
    settings: Settings | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Execute the verified 4-agent LangGraph SAR workflow (Triage, XAI, Compliance, Supervisor/Verifier).

    Records explicit V1 -> Verifier Critique -> V2 `reflection_trace`, evaluates the Binary 0/1 SAR Quality
    Rubric, and persists the closed-world report and execution traces to operational SQLite.

    Args:
        dataset_id: Target dataset identifier ("paysim" or "elliptic").
        record_id: Exact PaySim record_id (e.g. "ps_<64hex>_0000001_<16hex>") or Elliptic txId (e.g. "230425980").
        mode: Execution mode ("auto" to use configured .env provider, or "deterministic" offline mode).

    Returns:
        Investigation summary including `investigation_id`, `grounding_verified`, `recommended_action`,
        `reflection_trace`, `rubric` (0..6 binary criteria), and closed-world `final_report`.
    """
    clean_mode = str(mode).strip().lower()
    if clean_mode not in {"auto", "deterministic", "react"}:
        raise ConfigurationError(
            f"Unsupported investigation mode '{mode}'. Expected 'auto', 'deterministic', or 'react'."
        )

    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)

    if clean_mode == "react":
        from agents.sar_react_agent import run_sar_react_agent

        provider = create_llm_provider(active)
        react_result = run_sar_react_agent(
            dataset_id,
            record_id,
            settings=active,
            provider=provider,
        )
        validated = bool(react_result.validated) and _unverified_persistence_reason(
            react_result, validated=True
        ) is None
        rubric_payload: dict[str, Any] | None = None
        recommended_action: str | None = None
        assessment: Any = None
        if validated:
            rules = active.load_yaml_config("typologies.yaml")
            assessment = _score_case_with_track(
                ds_id,
                str(record_id),
                active,
                hops=2,
                max_nodes=120,
                top_k=10,
            )
            pattern_report = detect_graph_patterns(
                assessment.subgraph,
                settings=active,
                typologies_cfg=rules,
            )
            rubric = evaluate_sar_rubric(
                report=react_result.final_report or {},
                assessment=assessment,
                pattern_report=pattern_report,
                typology_rules=rules,
                grounding_verified=validated,
            )
            rubric_payload = rubric.model_dump(mode="json")
            recommended_action = _derive_recommended_action(
                react_result.final_report,
                assessment=assessment,
                typology_rules=rules,
            )

        retry_count, reflection_trace, persistence_traces = (
            _derive_react_execution_metadata(
                react_result,
                dataset_id=ds_id.value,
                record_id=str(record_id),
            )
        )
        investigation_id = (
            f"sar_react_{ds_id.value}_{str(record_id)[:12]}_{uuid.uuid4().hex}"
        )
        grounding_warnings = list(
            (react_result.validation_result or {}).get("warnings") or []
        )
        persisted = False
        persistence_error: str | None = None
        if persist:
            model_run_id = (
                str(assessment.model_run_id)
                if assessment is not None
                else str(
                    (react_result.validation_result or {}).get("model_run_id")
                    or "unavailable"
                )
            )
            persisted, persistence_error = _persist_react_investigation(
                settings=active,
                dataset_id=ds_id,
                record_id=str(record_id),
                investigation_id=investigation_id,
                model_run_id=model_run_id,
                react_result=react_result,
                validated=validated,
                recommended_action=recommended_action,
                grounding_warnings=grounding_warnings,
                traces=persistence_traces,
            )
        payload = {
            "investigation_id": investigation_id,
            "dataset_id": ds_id.value,
            "record_id": str(record_id),
            "execution_mode": "react",
            "status": react_result.final_status.upper(),
            "final_status": react_result.final_status,
            "validated": validated,
            "provider": react_result.provider,
            "requested_provider": react_result.requested_provider,
            "model": react_result.model,
            "requested_model": react_result.requested_model,
            "deterministic_fallback_used": react_result.deterministic_fallback_used,
            "fallback_reason": react_result.fallback_reason,
            "validation_binding": react_result.validation_binding,
            "grounding_verified": validated,
            "grounding_warnings": grounding_warnings,
            "retry_count": retry_count,
            "recommended_action": recommended_action,
            "reflection_trace": reflection_trace,
            "rubric": rubric_payload,
            "final_report": react_result.final_report if validated else None,
            "sar_agent_mode": "react",
            "sar_react_analysis": react_result.model_dump(mode="json"),
            "persisted": persisted,
            "persistence_error": persistence_error,
        }
        return assert_sanitized_output(payload, context="run_sar_investigation")

    rules = active.load_yaml_config("typologies.yaml")
    assessment = _score_case_with_track(ds_id, str(record_id), active, hops=2, max_nodes=120, top_k=10)
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=active, typologies_cfg=rules)

    provider = DeterministicLLMProvider() if clean_mode == "deterministic" else create_llm_provider(active)
    db_path = active.resolve_path(active.sqlite_db_path)
    result = run_investigation(
        assessment,
        pattern_report=pattern_report,
        typology_rules=rules,
        provider=provider,
        settings=active,
        db_path=db_path,
        persist=persist,
    )
    rubric = evaluate_sar_rubric(
        report=result.get("final_report") or {},
        assessment=assessment,
        pattern_report=pattern_report,
        typology_rules=rules,
        grounding_verified=bool(result.get("grounding_verified", False)),
    )
    payload = {
        "investigation_id": result["investigation_id"],
        "dataset_id": result["dataset_id"],
        "record_id": result["record_id"],
        "execution_mode": result["execution_mode"],
        "status": result["status"],
        "grounding_verified": result["grounding_verified"],
        "grounding_warnings": result["grounding_warnings"],
        "retry_count": result["retry_count"],
        "recommended_action": result["recommended_action"],
        "reflection_trace": result.get("reflection_trace") or [],
        "rubric": rubric.model_dump(mode="json"),
        "final_report": result["final_report"],
    }
    if clean_mode == "auto":
        # The caller did not choose the provider, so report which one actually ran.
        for key in ("requested_provider", "actual_provider", "deterministic_fallback_used"):
            payload[key] = result.get(key)
    return assert_sanitized_output(payload, context="run_sar_investigation")


def validate_investigation_report(
    dataset_id: str,
    record_id: str,
    report: Any,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate a draft SAR report against fresh closed-world evidence for the record.

    Returns passed, warnings, diagnostics, verified_claim_ids, and report_hash.
    """
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    clean_record = str(record_id).strip()
    if not clean_record:
        raise ConfigurationError("record_id cannot be empty.")
    if hasattr(report, "model_dump"):
        report_dict = report.model_dump(mode="json")
    elif isinstance(report, dict):
        report_dict = dict(report)
    else:
        raise ConfigurationError("report must be a dictionary or InvestigationReport.")
    report_hash = compute_report_hash(report_dict)
    assessment = _score_case_with_track(ds_id, clean_record, active, hops=2, max_nodes=120, top_k=10)
    if str(assessment.record_id) != clean_record or assessment.dataset_id != ds_id:
        payload = {
            "dataset_id": ds_id.value,
            "record_id": clean_record,
            "report_hash": report_hash,
            "model_run_id": assessment.model_run_id,
            "passed": False,
            "warnings": [
                "Validation binding mismatch: resolved evidence does not belong to the requested dataset and record."
            ],
            "diagnostics": [],
            "verified_claim_ids": [],
            "grounding_passed": False,
        }
        return assert_sanitized_output(payload, context="validate_investigation_report")
    rules = active.load_yaml_config("typologies.yaml")
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=active, typologies_cfg=rules)
    result = verify_investigation_report(
        report_dict,
        assessment,
        pattern_report,
        rules,
        extra_claims=[],
    )
    reference = build_reference_case(assessment, pattern_report, rules)
    result = with_review(result, review_report(report_dict, reference))
    payload = {
        "dataset_id": ds_id.value,
        "record_id": clean_record,
        "report_hash": report_hash,
        "model_run_id": assessment.model_run_id,
        "passed": bool(result.passed),
        "warnings": list(result.warnings),
        "diagnostics": [d.model_dump(mode="json") for d in result.diagnostics],
        "verified_claim_ids": list(result.verified_claim_ids),
        "grounding_passed": bool(result.passed),
    }
    return assert_sanitized_output(payload, context="validate_investigation_report")


def get_sanitized_case_resource(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Assemble sanitized read-only operational case JSON for `aml://case/{dataset_id}/{record_id}`."""
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    rules = active.load_yaml_config("typologies.yaml")
    db_path = active.resolve_path(active.sqlite_db_path)

    scored_row = ScoreRepository(db_path).get_scored_record(ds_id, str(record_id)) if db_path.is_file() else None
    if scored_row is not None:
        subgraph, _ = _extract_subgraph_neo4j_or_splits(ds_id, str(record_id), active, hops=2, max_nodes=120)
        pattern_report = detect_graph_patterns(subgraph, settings=active, typologies_cfg=rules)
        nx_metrics = subgraph.networkx_metrics or compute_subgraph_networkx_metrics(subgraph)
        datasets_cfg = active.load_yaml_config("datasets.yaml")
        disclaimer = str(datasets_cfg[ds_id.value]["label_semantics_disclaimer"]).strip()
        payload = {
            "resource_uri": f"aml://case/{ds_id.value}/{record_id}",
            "dataset_id": ds_id.value,
            "record_id": str(record_id),
            "graph_ontology": subgraph.graph_ontology,
            "entity_focus_label": scored_row["entity_focus_label"],
            "temporal_index": int(scored_row["temporal_index"]),
            "model_run_id": str(scored_row["model_run_id"]),
            "risk_score": float(scored_row["risk_score"]),
            "calibrated_probability": float(scored_row["calibrated_probability"]),
            "risk_tier": str(scored_row["risk_tier"]),
            "graph_contribution_ratio": float(scored_row["graph_contrib_ratio"]),
            "top_attributions": list(scored_row.get("top_attributions") or [])[:5],
            "pattern_counts": dict(pattern_report.pattern_counts),
            "subgraph_metrics": {
                "hop_depth": subgraph.hop_depth,
                "node_count": nx_metrics.node_count,
                "edge_count": nx_metrics.edge_count,
                "density": nx_metrics.density,
                "weakly_connected_components": nx_metrics.weakly_connected_components,
                "focal_metrics": nx_metrics.focal_metrics,
            },
            "label_semantics_disclaimer": disclaimer,
            "pattern_disclaimer": pattern_report.disclaimer,
            "ground_truth_policy": "masked_for_operational_inference",
        }
        return assert_sanitized_output(payload, context="aml://case")

    assessment = _score_case_with_track(ds_id, str(record_id), active, hops=2, max_nodes=120, top_k=5)
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=active, typologies_cfg=rules)
    nx_metrics = assessment.subgraph.networkx_metrics or compute_subgraph_networkx_metrics(assessment.subgraph)

    payload = {
        "resource_uri": f"aml://case/{ds_id.value}/{record_id}",
        "dataset_id": ds_id.value,
        "record_id": str(record_id),
        "graph_ontology": assessment.graph_ontology.value,
        "entity_focus_label": assessment.entity_focus_label,
        "temporal_index": assessment.temporal_index,
        "model_run_id": assessment.model_run_id,
        "risk_score": assessment.risk_score,
        "calibrated_probability": assessment.calibrated_probability,
        "risk_tier": assessment.risk_tier.value,
        "graph_contribution_ratio": assessment.graph_contribution_ratio,
        "top_attributions": [a.model_dump(mode="json") for a in assessment.top_attributions[:5]],
        "pattern_counts": dict(pattern_report.pattern_counts),
        "subgraph_metrics": {
            "hop_depth": assessment.subgraph.hop_depth,
            "node_count": nx_metrics.node_count,
            "edge_count": nx_metrics.edge_count,
            "density": nx_metrics.density,
            "weakly_connected_components": nx_metrics.weakly_connected_components,
            "focal_metrics": nx_metrics.focal_metrics,
        },
        "label_semantics_disclaimer": assessment.label_semantics_disclaimer,
        "pattern_disclaimer": pattern_report.disclaimer,
        "ground_truth_policy": "masked_for_operational_inference",
    }
    return assert_sanitized_output(payload, context="aml://case")


CLOSED_COPILOT_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_case_subgraph": get_case_subgraph,
    "detect_aml_patterns": detect_aml_patterns,
    "get_shap_explanation": get_shap_explanation,
    "get_typology_rules": get_typology_rules,
    "run_sar_investigation": run_sar_investigation,
}


def build_tool_json_schemas(
    registry: Mapping[str, Callable[..., Any]] = CLOSED_COPILOT_TOOLS,
) -> list[dict[str, Any]]:
    """Generate strict JSON Schemas dynamically from typed signatures & docstrings (Chapter 3)."""
    schemas: list[dict[str, Any]] = []
    for name, fn in registry.items():
        sig = inspect.signature(fn)
        hints = get_type_hints(fn)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param in sig.parameters.items():
            # Omit keyword-only runtime DI overrides such as `settings`
            if param.kind == inspect.Parameter.KEYWORD_ONLY:
                continue
            ann = hints.get(param_name, Any)
            prop_schema = TypeAdapter(ann).json_schema()
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
            else:
                prop_schema["default"] = param.default
            properties[param_name] = prop_schema

        doc = inspect.getdoc(fn) or ""
        schemas.append(
            {
                "name": name,
                "description": doc,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            }
        )
    return schemas


def build_function_tool_schemas(
    registry: Mapping[str, Callable[..., Any]] = CLOSED_COPILOT_TOOLS,
) -> list[dict[str, Any]]:
    """Wrap the closed tool JSON schemas in OpenAI-compatible function-calling format."""
    definitions: list[dict[str, Any]] = []
    for schema in build_tool_json_schemas(registry):
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": schema["name"],
                    "description": schema["description"],
                    "parameters": schema["parameters"],
                },
            }
        )
    return definitions


def read_typologies_yaml_text(*, settings: Settings | None = None) -> str:
    """Return read-only raw YAML text of `config/typologies.yaml` for MCP `aml://typologies`."""
    active = _resolve_settings(settings)
    target = active.resolve_path(active.config_dir) / "typologies.yaml"
    return target.read_text(encoding="utf-8")


def render_sar_compliance_prompt(dataset_id: str, record_id: str) -> str:
    """Build reusable analyst SAR compliance review prompt referencing MCP resources & tools."""
    ds_id = _parse_dataset_id(dataset_id)
    ontology = (
        "account_transfer_network (financial accounts + money transfers)"
        if ds_id == DatasetId.PAYSIM
        else "transaction_dependency_graph (Bitcoin transactions + UTXO payment flows)"
    )
    return json.dumps(
        {
            "role": "AML Compliance Senior Reviewer",
            "dataset_id": ds_id.value,
            "record_id": str(record_id),
            "graph_ontology": ontology,
            "required_resources": [
                f"aml://case/{ds_id.value}/{record_id}",
                "aml://typologies",
            ],
            "recommended_tools": [
                "get_case_subgraph",
                "detect_aml_patterns",
                "get_shap_explanation",
                "run_sar_investigation",
            ],
            "compliance_instructions": (
                "Inspect the case subgraph topology metrics, TreeSHAP feature drivers, deterministic pattern counts, "
                "and configured typology rules strictly within the dataset's graph ontology. "
                "Enumerate plausible benign alternatives, preserve non-proof caveats (proxy labels != confirmed AML), "
                "and never reference evaluation ground-truth fields (isFraud, class)."
            ),
        },
        indent=2,
    )
