"""Pattern Detector Agent: bounded ReAct investigation grounded in deterministic AML tools.

The LLM selects tools dynamically through the reusable ReAct runtime. The final
structured result is always grounded in the deterministic detector output. A
pattern type or evidence reference that is not present in that output is never
reported; it is recorded as an ignored ungrounded claim instead.

Dataset isolation is preserved: PaySim and Elliptic evidence never mix, and the
canonical report must belong to the requested dataset and focal record.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Literal

from pydantic import Field

from agents.aml_tools import (
    CLOSED_COPILOT_TOOLS,
    assert_sanitized_output,
    build_tool_json_schemas,
)
from agents.providers.base import BaseLLMProvider, ToolDefinition
from agents.react_runtime import ReActResult, ReActRuntime, ReActTool
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.contracts import StrictBaseModel
from domain.enums import GraphOntology
from graph.pattern_detector import PatternDetectionFinding, PatternDetectionReport

PATTERN_AGENT_TOOL_NAMES: tuple[str, ...] = (
    "get_case_subgraph",
    "detect_aml_patterns",
    "get_typology_rules",
)

PatternAgentStatus = Literal[
    "completed",
    "max_iterations",
    "provider_error",
    "invalid_final_answer",
    "deterministic_fallback",
]


class PatternEvidenceReference(StrictBaseModel):
    """Evidence reference resolved from a real deterministic detector finding."""

    pattern_type: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    involved_nodes: list[str] = Field(min_length=1)
    relevant_edges: list[str] = Field(min_length=1)
    source: str = "deterministic_pattern_detector"


class PatternAnalysisResult(StrictBaseModel):
    """Structured Pattern Detector output with grounded evidence and telemetry."""

    case_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    record_id: str = Field(min_length=1)
    detected_patterns: list[PatternDetectionFinding]
    evidence_references: list[PatternEvidenceReference]
    graph_observations: dict[str, Any]
    relevant_typology_rules: list[str]
    decision_summary: str = Field(min_length=1)
    investigation_limitations: list[str]
    execution_trace: list[dict[str, Any]]
    llm_declared_pattern_types: list[str]
    analyst_interpretation: str | None = None
    # `provider` is the provider that actually executed the analysis. In deterministic
    # fallback it is "deterministic"; `requested_provider` keeps the configured provider.
    provider: str
    requested_provider: str
    model: str
    requested_model: str | None = None
    actual_provider: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = Field(ge=0.0)
    iterations: int = Field(ge=0)
    final_status: PatternAgentStatus
    deterministic_fallback_used: bool
    fallback_reason: str | None = None
    pattern_report: PatternDetectionReport


def _resolve_executors(
    settings: Settings,
    overrides: Mapping[str, Callable[..., Any]] | None,
) -> dict[str, Callable[..., Any]]:
    """Bind the closed AML tools to settings, or use explicit test executors."""
    if overrides is not None:
        missing = [name for name in PATTERN_AGENT_TOOL_NAMES if name not in overrides]
        if missing:
            raise ProviderConfigError(
                f"Pattern agent tool executors missing: {', '.join(missing)}."
            )
        return {name: overrides[name] for name in PATTERN_AGENT_TOOL_NAMES}
    return {
        name: partial(CLOSED_COPILOT_TOOLS[name], settings=settings)
        for name in PATTERN_AGENT_TOOL_NAMES
    }


def _guard_dataset_access(
    executors: Mapping[str, Callable[..., Any]],
    dataset_id: str,
) -> dict[str, Callable[..., Any]]:
    """Reject any tool call that asks for a dataset other than the case dataset."""

    def _wrap(name: str, executor: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(**kwargs: Any) -> Any:
            requested = kwargs.get("dataset_id")
            if requested is not None and str(requested).strip().lower() != dataset_id:
                raise ProviderConfigError(
                    f"Cross-dataset tool access denied: '{name}' requested "
                    f"dataset '{requested}' during a '{dataset_id}' investigation."
                )
            return executor(**kwargs)

        return guarded

    return {name: _wrap(name, executor) for name, executor in executors.items()}


def _build_tool_definitions() -> list[ToolDefinition]:
    schemas = build_tool_json_schemas(
        {name: CLOSED_COPILOT_TOOLS[name] for name in PATTERN_AGENT_TOOL_NAMES}
    )
    return [ToolDefinition.from_schema(schema) for schema in schemas]


def _build_system_prompt() -> str:
    return (
        "You are the Pattern Detector Agent in a forensic AML investigation. "
        "Investigate suspicious transaction patterns with the provided tools only. "
        "You must decide each next tool from the observations you have already received. "
        "Use get_case_subgraph for graph evidence, detect_aml_patterns for deterministic "
        "pattern detection, and get_typology_rules for configured AML typologies. "
        "Never invent a pattern, an entity, an edge, or a typology. Only report pattern "
        "types that the deterministic detector actually returned. Preserve dataset "
        "isolation: never mix PaySim account-transfer evidence with Elliptic "
        "transaction-dependency evidence. Do not use or request ground-truth labels. "
        "When you have enough evidence, stop calling tools and write your final answer. "
        "Your final answer must be a JSON object with keys: "
        "\"detected_patterns\" (list of pattern type strings returned by the detector), "
        "\"summary\" (short interpretation), and \"limitations\" (list of strings)."
    )


def _build_user_prompt(dataset_id: str, record_id: str) -> str:
    ontology = (
        "account_transfer_network"
        if dataset_id == "paysim"
        else "transaction_dependency_graph"
    )
    return (
        f"Investigate dataset '{dataset_id}' with graph ontology '{ontology}' for "
        f"focal record '{record_id}'. Start from the case subgraph, run the "
        "deterministic detector, and retrieve applicable typology rules. Then return "
        "the final JSON answer. Do not state any pattern type that the detector did "
        "not return."
    )


def _parse_final_answer(
    content: str | None,
) -> tuple[dict[str, Any], list[str], bool]:
    """Parse the final JSON answer safely and return `(parsed, declared, parse_ok)`.

    `parse_ok` is True only when the answer is a JSON object. Invalid text, an empty
    answer, or a non-object JSON value give `({}, [], False)`, and the caller must not
    label the run as a successful structured ReAct completion.
    """
    if not content:
        return {}, [], False
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}, [], False
    if not isinstance(parsed, dict):
        return {}, [], False
    raw_declared = (
        parsed.get("detected_patterns")
        or parsed.get("pattern_types")
        or parsed.get("patterns")
        or []
    )
    declared: list[str] = []
    if isinstance(raw_declared, list):
        for item in raw_declared:
            if isinstance(item, str) and item.strip():
                declared.append(item.strip().upper())
            elif isinstance(item, dict):
                value = item.get("pattern_type") or item.get("type")
                if isinstance(value, str) and value.strip():
                    declared.append(value.strip().upper())
    return parsed, declared, True


def _extract_observation_payloads(
    result: ReActResult,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    subgraphs: list[dict[str, Any]] = []
    detectors: list[dict[str, Any]] = []
    typologies: list[dict[str, Any]] = []
    for step in result.steps:
        for observation in step.tool_calls:
            if observation.status != "ok":
                continue
            if observation.tool_name == "get_case_subgraph":
                subgraphs.append(observation.observation)
            elif observation.tool_name == "detect_aml_patterns":
                detectors.append(observation.observation)
            elif observation.tool_name == "get_typology_rules":
                typologies.append(observation.observation)
    return subgraphs, detectors, typologies


def _validate_report(
    payload: Mapping[str, Any],
    *,
    dataset_id: str,
    record_id: str,
) -> PatternDetectionReport | None:
    try:
        assert_sanitized_output(dict(payload), context="pattern_react_detector")
        report = PatternDetectionReport.model_validate(dict(payload))
    except Exception:
        return None
    if report.dataset_id.value != dataset_id:
        return None
    if report.case_id != record_id:
        return None
    expected_ontology = (
        GraphOntology.ACCOUNT_TRANSFER_NETWORK
        if dataset_id == "paysim"
        else GraphOntology.TRANSACTION_DEPENDENCY_GRAPH
    )
    if report.graph_ontology != expected_ontology:
        return None
    return report


def _graph_observations(
    subgraphs: list[dict[str, Any]],
    *,
    dataset_id: str,
) -> dict[str, Any]:
    expected_ontology = (
        "account_transfer_network" if dataset_id == "paysim" else "transaction_dependency_graph"
    )
    for payload in reversed(subgraphs):
        if payload.get("graph_ontology") != expected_ontology:
            continue
        if str(payload.get("dataset_id")) not in {"", "None", dataset_id}:
            continue
        nodes = payload.get("nodes") or []
        edges = payload.get("edges") or []
        return {
            "graph_ontology": payload.get("graph_ontology"),
            "graph_source": payload.get("graph_source"),
            "hop_depth": payload.get("hop_depth"),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "networkx_metrics": payload.get("networkx_metrics"),
        }
    return {}


def _typology_ids(typology_payloads: list[dict[str, Any]], *, dataset_id: str) -> list[str]:
    for payload in reversed(typology_payloads):
        typologies = payload.get("typologies")
        if not isinstance(typologies, dict):
            continue
        return sorted(
            str(key)
            for key, value in typologies.items()
            if not isinstance(value, dict)
            or str(value.get("dataset_id") or dataset_id) == dataset_id
        )
    return []


def _decision_summary(result: ReActResult) -> str:
    if not result.steps:
        return "No ReAct turn was executed."
    text = " | ".join(step.decision_summary for step in result.steps)
    return text[:4000]


def _interpretation(parsed: Mapping[str, Any]) -> str | None:
    """Return only the declared free-text summary of a valid structured answer.

    Raw unparsed model text is never reused as an analyst interpretation, so prose
    that names entities or evidence outside the detector output cannot enter the result.
    """
    summary = parsed.get("summary") if isinstance(parsed, Mapping) else None
    if isinstance(summary, str) and summary.strip():
        return summary.strip()[:2000]
    return None


def _call_detector(
    executors: Mapping[str, Callable[..., Any]],
    dataset_id: str,
    record_id: str,
) -> PatternDetectionReport:
    payload = executors["detect_aml_patterns"](dataset_id=dataset_id, record_id=record_id)
    report = _validate_report(payload, dataset_id=dataset_id, record_id=record_id)
    if report is None:
        raise ProviderConfigError(
            "Deterministic detector returned a report that does not match the requested "
            "dataset and focal record; refusing to ground the ReAct result."
        )
    return report


def _build_fallback_result(
    *,
    executors: Mapping[str, Callable[..., Any]] | None,
    provider_name: str,
    requested_model: str,
    dataset_id: str,
    record_id: str,
    reason: str,
    latency_ms: float,
    report: PatternDetectionReport | None = None,
    typology_payload: Mapping[str, Any] | None = None,
) -> PatternAnalysisResult:
    if report is None:
        if executors is None:
            raise ProviderConfigError(
                "Deterministic fallback requires a detector report or detector executors."
            )
        report = _call_detector(executors, dataset_id, record_id)
    typology_ids: list[str] = []
    if typology_payload is not None:
        typology_ids = _typology_ids([dict(typology_payload)], dataset_id=dataset_id)
    elif executors is not None:
        try:
            typology_payload = executors["get_typology_rules"](dataset_id=dataset_id)
            typology_ids = _typology_ids([typology_payload], dataset_id=dataset_id)
        except Exception:
            typology_ids = []
    limitations = list(report.limitations)
    limitations.append(
        f"Deterministic fallback used; the ReAct loop did not complete ({reason})."
    )
    limitations.append(
        "Graph topology was not queried by the ReAct agent in fallback mode."
    )
    return PatternAnalysisResult(
        case_id=report.case_id,
        dataset_id=report.dataset_id.value,
        record_id=record_id,
        detected_patterns=list(report.patterns_detected),
        evidence_references=_evidence_references(report),
        graph_observations={},
        relevant_typology_rules=typology_ids,
        decision_summary=f"Deterministic fallback: {reason}.",
        investigation_limitations=limitations,
        execution_trace=[],
        llm_declared_pattern_types=[],
        analyst_interpretation=None,
        provider="deterministic",
        requested_provider=provider_name,
        actual_provider="deterministic",
        model="deterministic",
        requested_model=requested_model,
        prompt_tokens=None,
        completion_tokens=None,
        latency_ms=latency_ms,
        iterations=0,
        final_status="deterministic_fallback",
        deterministic_fallback_used=True,
        fallback_reason=reason,
        pattern_report=report,
    )


def build_pattern_fallback_from_report(
    report: PatternDetectionReport,
    *,
    dataset_id: str,
    record_id: str,
    provider: BaseLLMProvider,
    reason: str,
    typology_rules: Mapping[str, Any] | None = None,
) -> PatternAnalysisResult:
    """Build an honestly labelled deterministic fallback result from a precomputed report.

    Used when the LLM provider is unavailable before the graph starts, so the ReAct
    loop cannot run at all. No tool is called and no ReAct step is claimed.
    """
    if report.dataset_id.value != dataset_id or report.case_id != record_id:
        raise ProviderConfigError(
            "Deterministic fallback report does not match the requested dataset and "
            "focal record; refusing to ground the result."
        )
    typology_payload = None
    if typology_rules is not None:
        nested = typology_rules.get("typologies")
        typology_payload = {
            "typologies": dict(nested) if isinstance(nested, Mapping) else dict(typology_rules)
        }
    return _build_fallback_result(
        executors=None,
        provider_name=provider.provider_name,
        requested_model=str(provider.model or provider.provider_name),
        dataset_id=dataset_id,
        record_id=record_id,
        reason=reason,
        latency_ms=0.0,
        report=report,
        typology_payload=typology_payload,
    )


def _evidence_references(report: PatternDetectionReport) -> list[PatternEvidenceReference]:
    return [
        PatternEvidenceReference(
            pattern_type=finding.pattern_type.value,
            case_id=finding.case_id,
            involved_nodes=list(finding.involved_nodes),
            relevant_edges=list(finding.relevant_edges),
        )
        for finding in report.patterns_detected
    ]


def _grounded_result(
    *,
    result: ReActResult,
    executors: Mapping[str, Callable[..., Any]],
    dataset_id: str,
    record_id: str,
    provider: BaseLLMProvider,
) -> PatternAnalysisResult:
    subgraphs, detectors, typologies = _extract_observation_payloads(result)
    report: PatternDetectionReport | None = None
    for payload in reversed(detectors):
        report = _validate_report(payload, dataset_id=dataset_id, record_id=record_id)
        if report is not None:
            break
    if report is None:
        # Verification step: the canonical detector grounds the LLM interpretation.
        report = _call_detector(executors, dataset_id, record_id)

    parsed, declared, parse_ok = _parse_final_answer(result.final_answer)
    canonical_types = {finding.pattern_type.value for finding in report.patterns_detected}
    ungrounded = sorted(set(declared) - canonical_types)

    limitations = list(report.limitations)
    final_status: PatternAgentStatus = result.status
    if not parse_ok and result.status == "completed":
        final_status = "invalid_final_answer"
        limitations.append(
            "The final model answer was not a valid JSON object; no analyst "
            "interpretation was added and only deterministic detector output is reported."
        )
    if result.status == "max_iterations":
        limitations.append(
            "ReAct loop stopped at the maximum iteration limit; the analysis uses the "
            "deterministic detector output collected so far."
        )
    if result.status == "provider_error" and result.error_message:
        limitations.append(f"Provider error ended the ReAct loop early: {result.error_message}")
    if ungrounded:
        limitations.append(
            "Ignored ungrounded pattern type(s) not returned by the deterministic "
            f"detector: {', '.join(ungrounded)}."
        )
    if not subgraphs:
        limitations.append(
            "The ReAct agent did not query graph topology; graph observations are absent."
        )
    if not typologies:
        limitations.append(
            "The ReAct agent did not retrieve typology rules; no typology rule was mapped."
        )

    return PatternAnalysisResult(
        case_id=report.case_id,
        dataset_id=report.dataset_id.value,
        record_id=record_id,
        detected_patterns=list(report.patterns_detected),
        evidence_references=_evidence_references(report),
        graph_observations=_graph_observations(subgraphs, dataset_id=dataset_id),
        relevant_typology_rules=_typology_ids(typologies, dataset_id=dataset_id),
        decision_summary=_decision_summary(result),
        investigation_limitations=limitations,
        execution_trace=[step.model_dump(mode="json") for step in result.steps],
        llm_declared_pattern_types=declared,
        # A summary written around a pattern that does not exist cannot be trusted.
        analyst_interpretation=_interpretation(parsed) if parse_ok and not ungrounded else None,
        provider=result.provider,
        requested_provider=provider.provider_name,
        actual_provider=result.provider,
        model=result.model,
        requested_model=str(provider.model or result.model),
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        latency_ms=result.latency_ms,
        iterations=result.iterations,
        final_status=final_status,
        deterministic_fallback_used=False,
        fallback_reason=None,
        pattern_report=report,
    )


def _provider_available(provider: BaseLLMProvider) -> bool:
    if not provider.supports_tool_calling:
        return False
    try:
        return bool(provider.is_available())
    except Exception:
        return False


def run_pattern_react_agent(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings,
    provider: BaseLLMProvider,
    tool_executors: Mapping[str, Callable[..., Any]] | None = None,
    max_iterations: int | None = None,
    allow_deterministic_fallback: bool | None = None,
) -> PatternAnalysisResult:
    """Run the bounded ReAct Pattern Detector and return a grounded structured result."""
    clean_dataset = str(dataset_id).strip().lower()
    if clean_dataset not in {"paysim", "elliptic"}:
        raise ProviderConfigError(
            f"Unsupported dataset_id '{dataset_id}'. Expected 'paysim' or 'elliptic'."
        )
    clean_record = str(record_id).strip()
    if not clean_record:
        raise ProviderConfigError("record_id cannot be empty.")
    fallback_allowed = (
        settings.pattern_agent_deterministic_fallback
        if allow_deterministic_fallback is None
        else bool(allow_deterministic_fallback)
    )
    executors = _guard_dataset_access(
        _resolve_executors(settings, tool_executors), clean_dataset
    )
    iterations = int(max_iterations or settings.pattern_agent_max_iterations)
    started = time.perf_counter()
    if not _provider_available(provider):
        reason = f"provider '{provider.provider_name}' is unavailable or lacks tool calling"
        if fallback_allowed:
            return _build_fallback_result(
                executors=executors,
                provider_name=provider.provider_name,
                requested_model=str(provider.model or provider.provider_name),
                dataset_id=clean_dataset,
                record_id=clean_record,
                reason=reason,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        raise ProviderConfigError(
            f"Pattern ReAct agent cannot run: {reason}. Enable "
            "PATTERN_AGENT_DETERMINISTIC_FALLBACK or start a tool-calling provider."
        )

    bound_tools = [
        ReActTool(definition=definition, executor=executors[definition.name])
        for definition in _build_tool_definitions()
    ]
    runtime = ReActRuntime(
        provider=provider,
        tools=bound_tools,
        max_iterations=iterations,
    )
    result = runtime.run(
        system_prompt=_build_system_prompt(),
        user_message=_build_user_prompt(clean_dataset, clean_record),
    )

    if result.status == "provider_error":
        if fallback_allowed:
            return _build_fallback_result(
                executors=executors,
                provider_name=provider.provider_name,
                requested_model=str(provider.model or provider.provider_name),
                dataset_id=clean_dataset,
                record_id=clean_record,
                reason=result.error_message or "provider error",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        raise ProviderConfigError(
            f"Pattern ReAct agent provider error: {result.error_message or 'unknown error'}"
        )

    return _grounded_result(
        result=result,
        executors=executors,
        dataset_id=clean_dataset,
        record_id=clean_record,
        provider=provider,
    )
