"""SAR Generator Agent: bounded ReAct investigation that drafts a grounded SAR.

The LLM selects evidence, SHAP, pattern, and validation tools dynamically. The
final report is validated by the existing closed-world verifier before it is
returned. Deterministic fallback remains available when the provider is
unavailable or fails mid-loop.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, Literal

from pydantic import Field

from agents.aml_tools import (
    detect_aml_patterns,
    get_case_subgraph,
    get_shap_explanation,
    run_sar_investigation,
    validate_investigation_report,
)
from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    ToolCall,
    ToolCompletionResult,
    ToolDefinition,
    normalize_tool_definitions,
    validate_tool_arguments,
)
from agents.react_runtime import ReActResult, ReActRuntime, ReActTool
from agents.state import InvestigationReport
from agents.verifier import compute_report_hash
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.contracts import StrictBaseModel


SAR_AGENT_TOOL_NAMES: tuple[str, ...] = (
    "get_case_subgraph",
    "get_shap_explanation",
    "detect_aml_patterns",
    "compile_grounded_report",
    "validate_investigation_report",
)
COMPILE_TOOL_NAME = "compile_grounded_report"

RETRIEVAL_TOOL_NAMES: frozenset[str] = frozenset(
    {"get_case_subgraph", "get_shap_explanation", "detect_aml_patterns"}
)

SarAgentStatus = Literal[
    "completed",
    "validation_failed",
    "max_iterations",
    "provider_error",
    "invalid_final_answer",
    "deterministic_fallback",
]


class SarReActResult(StrictBaseModel):
    """Structured SAR ReAct output with a validated or explicitly failed draft."""

    record_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    final_report: dict[str, Any] | None = None
    validation_result: dict[str, Any] | None = None
    final_status: SarAgentStatus
    execution_trace: list[dict[str, Any]] = Field(default_factory=list)
    decision_summary: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    requested_provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    requested_model: str | None = None
    actual_provider: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = Field(ge=0.0)
    iterations: int = Field(ge=0)
    deterministic_fallback_used: bool = False
    fallback_reason: str | None = None
    validated: bool = False
    validation_binding: dict[str, Any] | None = None


def compile_grounded_report(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compile the SAR draft from verified evidence; returns report_hash."""
    # The model decides what to look at and when to conclude. The code writes the facts.
    payload = run_sar_investigation(
        dataset_id, record_id, mode="deterministic", settings=settings, persist=False
    )
    return {"dataset_id": dataset_id, "record_id": record_id, "report": payload["final_report"]}


def _compiled_summary(report: dict[str, Any], report_hash: str) -> dict[str, Any]:
    """What the model needs to know about a compiled draft. The draft itself stays in the code."""
    return {
        "report_hash": report_hash,
        "recommended_action": report["recommended_next_steps"][0]["action_code"],
        "typology_ids": ", ".join(item["typology_id"] for item in report["typology_mapping"]),
        "claim_count": sum(
            len(report[key]) for key in ("summary_claims", "typology_claims", "next_step_claims")
        ),
        "next_step": "Validate it with report {'report_hash': '<report_hash>'}.",
    }


_SAR_TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "get_case_subgraph": get_case_subgraph,
    "get_shap_explanation": get_shap_explanation,
    "detect_aml_patterns": detect_aml_patterns,
    "compile_grounded_report": compile_grounded_report,
    "validate_investigation_report": validate_investigation_report,
}


def _resolve_executors(
    settings: Settings,
    overrides: Mapping[str, Callable[..., Any]] | None,
) -> dict[str, Callable[..., Any]]:
    if overrides is not None:
        missing = [
            name
            for name in SAR_AGENT_TOOL_NAMES
            if name not in overrides and name != COMPILE_TOOL_NAME
        ]
        if missing:
            raise ProviderConfigError(
                f"SAR agent tool executors missing: {', '.join(missing)}."
            )
        return {name: overrides[name] for name in SAR_AGENT_TOOL_NAMES if name in overrides}
    return {
        name: partial(_SAR_TOOL_FUNCTIONS[name], settings=settings)
        for name in SAR_AGENT_TOOL_NAMES
    }


def _guard_dataset_access(
    executors: Mapping[str, Callable[..., Any]],
    dataset_id: str,
    record_id: str,
) -> dict[str, Callable[..., Any]]:
    def _wrap(name: str, executor: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(**kwargs: Any) -> Any:
            requested = kwargs.get("dataset_id")
            if requested is not None and str(requested).strip().lower() != dataset_id:
                raise ProviderConfigError(
                    f"Cross-dataset tool access denied: '{name}' requested "
                    f"dataset '{requested}' during a '{dataset_id}' SAR investigation."
                )
            requested_record = kwargs.get("record_id")
            if requested_record is not None and str(requested_record).strip() != record_id:
                raise ProviderConfigError(
                    f"Cross-record tool access denied: '{name}' requested record "
                    f"'{requested_record}' during a '{record_id}' SAR investigation."
                )
            return executor(**kwargs)

        return guarded

    return {name: _wrap(name, executor) for name, executor in executors.items()}


def _bound_validation_failure(
    *,
    dataset_id: str,
    record_id: str,
    report_hash: str | None,
    source: str,
    reason: str,
    completed: bool = False,
    executed: bool = True,
    raw_report_hash: str | None = None,
) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "record_id": record_id,
        "report_hash": report_hash,
        "raw_report_hash": raw_report_hash,
        "passed": False,
        "warnings": [reason],
        "diagnostics": [],
        "verified_claim_ids": [],
        "grounding_passed": False,
        "validation_source": source,
        "validation_binding_verified": False,
        "validation_completed": completed,
        "executed": executed,
    }


def _bind_validation_result(
    result: Any,
    *,
    dataset_id: str,
    record_id: str,
    report_hash: str | None,
    source: str,
) -> dict[str, Any]:
    """Attach and verify exact report, dataset, and record binding on a validation result."""
    if report_hash is None:
        return _bound_validation_failure(
            dataset_id=dataset_id,
            record_id=record_id,
            report_hash=None,
            source=source,
            reason="Validation rejected: report hash is missing.",
        )
    if not isinstance(result, dict):
        return _bound_validation_failure(
            dataset_id=dataset_id,
            record_id=record_id,
            report_hash=report_hash,
            source=source,
            reason="Validation rejected: result is not a structured object.",
        )
    result_dataset = str(result.get("dataset_id") or "").strip().lower()
    result_record = str(result.get("record_id") or "").strip()
    if result_dataset != dataset_id or result_record != record_id:
        return _bound_validation_failure(
            dataset_id=dataset_id,
            record_id=record_id,
            report_hash=report_hash,
            source=source,
            reason=(
                "Validation binding mismatch: expected dataset "
                f"'{dataset_id}' record '{record_id}', got dataset "
                f"'{result_dataset}' record '{result_record}'."
            ),
            completed=True,
        )
    raw_report_hash = result.get("report_hash")
    if not isinstance(raw_report_hash, str) or not raw_report_hash.strip():
        return _bound_validation_failure(
            dataset_id=dataset_id,
            record_id=record_id,
            report_hash=report_hash,
            source=source,
            reason="Validation rejected: result carries no original report hash.",
            completed=True,
        )
    if raw_report_hash.strip() != report_hash:
        return _bound_validation_failure(
            dataset_id=dataset_id,
            record_id=record_id,
            report_hash=report_hash,
            source=source,
            reason=(
                "Validation binding mismatch: the validation result was produced for "
                "a different report hash."
            ),
            completed=True,
            raw_report_hash=raw_report_hash,
        )
    completed = bool(result.get("validation_completed", True))
    bound = dict(result)
    bound["dataset_id"] = dataset_id
    bound["record_id"] = record_id
    bound["report_hash"] = report_hash
    bound["raw_report_hash"] = raw_report_hash
    bound["validation_source"] = source
    bound["validation_completed"] = completed
    bound["validation_binding_verified"] = bool(
        result.get("validation_binding_verified", True)
    ) and completed
    bound["passed"] = bool(result.get("passed"))
    return bound


def validation_matches_binding(
    validation: Any,
    *,
    report_hash: str | None,
    dataset_id: str,
    record_id: str,
) -> bool:
    """Return True only when a validation result is bound to the exact report and record."""
    if not isinstance(validation, dict):
        return False
    if not report_hash:
        return False
    bound_hash = validation.get("report_hash")
    if not isinstance(bound_hash, str) or not bound_hash or bound_hash != report_hash:
        return False
    if str(validation.get("dataset_id") or "").strip().lower() != dataset_id:
        return False
    if str(validation.get("record_id") or "").strip() != record_id:
        return False
    if validation.get("validation_binding_verified") is not True:
        return False
    return True


def _build_tool_definitions() -> list[ToolDefinition]:
    from agents.aml_tools import build_tool_json_schemas

    schemas = build_tool_json_schemas(_SAR_TOOL_FUNCTIONS)
    definitions = [ToolDefinition.from_schema(schema) for schema in schemas]
    for definition in definitions:
        if definition.name == "validate_investigation_report":
            properties = definition.parameters.get("properties")
            if isinstance(properties, dict) and "report" in properties:
                properties["report"] = {
                    "type": "object",
                    "description": (
                        "Complete InvestigationReport JSON object, or {'report_hash': '...'} "
                        "of a compiled draft."
                    ),
                }
    return definitions


def _build_system_prompt() -> str:
    return (
        "SAR Generator. Reason step by step with tools; never invent a value. "
        "1) Retrieve graph, SHAP, and patterns, each once. "
        "2) Call compile_grounded_report: code drafts from verified evidence the fields "
        "executive_summary, summary_claims, typology_mapping, typology_claims, "
        "recommended_next_steps, next_step_claims, sentence_bindings, evidence_refs, "
        "limitations_and_uncertainty, benign_alternatives, pattern_summary. "
        "3) Compare it with what you retrieved (HAS_RISK_SCORE, tier, patterns, action_code: "
        "DISMISS_LOW_RISK, MONITOR, ENHANCED_DUE_DILIGENCE, ESCALATE_STR_REVIEW). "
        "4) Call validate_investigation_report with report {\"report_hash\": \"...\"}. "
        "5) When passed=true, reply with only {\"report_hash\": \"...\"}, or the full validated "
        "report as JSON. A plain-text answer is rejected."
    )


def _build_user_prompt(dataset_id: str, record_id: str) -> str:
    return (
        f"Generate a SAR draft for dataset '{dataset_id}' and record '{record_id}'. "
        "Retrieve graph, SHAP, and patterns, compile, validate, and return validated JSON only."
    )


def _parse_final_answer(
    content: str | None, compiled: Mapping[str, dict[str, Any]] | None = None
) -> tuple[dict[str, Any] | None, bool]:
    if not content:
        return None, False
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None, False
    if not isinstance(parsed, dict):
        return None, False
    if set(parsed) == {"report_hash"}:
        # Only a draft that was compiled in this run can be named by its hash.
        parsed = (compiled or {}).get(str(parsed["report_hash"]).strip())
        if parsed is None:
            return None, False
    try:
        report = InvestigationReport.model_validate(parsed)
    except Exception:
        return parsed, False
    return report.model_dump(mode="json"), True


def _provider_available(provider: BaseLLMProvider) -> bool:
    if not provider.supports_tool_calling:
        return False
    try:
        return bool(provider.is_available())
    except Exception:
        return False


def _decision_summary(result: ReActResult) -> str:
    if not result.steps:
        return "No ReAct turn was executed."
    return " | ".join(step.decision_summary for step in result.steps)[:4000]


def _build_deterministic_result(
    *,
    provider: BaseLLMProvider,
    dataset_id: str,
    record_id: str,
    settings: Settings,
    reason: str,
    started: float,
) -> SarReActResult:
    report: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    report_hash: str | None = None
    try:
        # The outer ReAct entry point owns persistence. The fallback supplies the
        # deterministic report only, so one failed ReAct run creates one record.
        payload = run_sar_investigation(
            dataset_id,
            record_id,
            mode="deterministic",
            settings=settings,
            persist=False,
        )
        report = payload.get("final_report")
    except Exception as exc:
        reason = f"{reason}; deterministic fallback failed: {type(exc).__name__}: {exc}"
    if report is not None:
        report_hash = compute_report_hash(report)
        if report_hash is None:
            validation = _bound_validation_failure(
                dataset_id=dataset_id,
                record_id=record_id,
                report_hash=None,
                source="deterministic_fallback",
                reason="Deterministic fallback report hash is missing.",
            )
        else:
            try:
                raw_validation = validate_investigation_report(
                    dataset_id,
                    record_id,
                    report,
                    settings=settings,
                )
            except Exception as exc:
                raw_validation = None
                validation_error = f"Validation could not be completed: {type(exc).__name__}: {exc}"
            else:
                validation_error = "Validation could not be completed."
            if raw_validation is not None:
                validation = _bind_validation_result(
                    raw_validation,
                    dataset_id=dataset_id,
                    record_id=record_id,
                    report_hash=report_hash,
                    source="deterministic_fallback",
                )
            else:
                validation = _bound_validation_failure(
                    dataset_id=dataset_id,
                    record_id=record_id,
                    report_hash=report_hash,
                    source="deterministic_fallback",
                    reason=validation_error,
                )
    validated = bool(
        report is not None
        and report_hash is not None
        and validation is not None
        and validation.get("passed") is True
        and validation_matches_binding(
            validation,
            report_hash=report_hash,
            dataset_id=dataset_id,
            record_id=record_id,
        )
    )
    validation_binding = {
        "source": "deterministic_fallback" if report is not None else None,
        "report_hash": report_hash,
        "dataset_id": dataset_id,
        "record_id": record_id,
        "outcome": (
            "passed" if validated else ("failed" if report is not None else "not_validated")
        ),
        "passed": validated,
        "revalidation_required": False,
        "revalidation_reason": None,
    }
    return SarReActResult(
        record_id=record_id,
        dataset_id=dataset_id,
        final_report=report if validated else None,
        validation_result=validation,
        final_status="deterministic_fallback",
        execution_trace=[],
        decision_summary=f"Deterministic fallback: {reason}.",
        provider="deterministic",
        requested_provider=provider.provider_name,
        actual_provider="deterministic",
        model="deterministic",
        requested_model=str(provider.model or provider.provider_name),
        prompt_tokens=None,
        completion_tokens=None,
        latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        iterations=0,
        deterministic_fallback_used=True,
        fallback_reason=reason,
        validated=validated,
        validation_binding=validation_binding,
    )


def run_sar_react_agent(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings,
    provider: BaseLLMProvider,
    tool_executors: Mapping[str, Callable[..., Any]] | None = None,
    max_iterations: int | None = None,
    allow_deterministic_fallback: bool | None = None,
) -> SarReActResult:
    """Run the bounded ReAct SAR Generator and return a grounded structured result."""
    clean_dataset = str(dataset_id).strip().lower()
    if clean_dataset not in {"paysim", "elliptic"}:
        raise ProviderConfigError(
            f"Unsupported dataset_id '{dataset_id}'. Expected 'paysim' or 'elliptic'."
        )
    clean_record = str(record_id).strip()
    if not clean_record:
        raise ProviderConfigError("record_id cannot be empty.")

    fallback_allowed = (
        True if allow_deterministic_fallback is None else bool(allow_deterministic_fallback)
    )
    max_total = int(
        max_iterations
        or getattr(settings, "sar_agent_max_total_iterations", None)
        or getattr(settings, "sar_agent_max_iterations", None)
        or 8
    )
    max_retrieval = int(getattr(settings, "sar_agent_max_retrieval_calls", 4) or 0)
    max_validation = int(getattr(settings, "sar_agent_max_validation_attempts", 3) or 0)
    max_revisions = int(getattr(settings, "sar_agent_max_revisions", 2) or 0)

    raw_executors = _guard_dataset_access(
        _resolve_executors(settings, tool_executors), clean_dataset, clean_record
    )
    retrieval_calls = 0
    validation_calls = 0
    validation_failures = 0
    retrieval_cache: dict[str, Any] = {}
    retrieved: set[str] = set()
    compiled: dict[str, dict[str, Any]] = {}
    runtime_holder: dict[str, ReActRuntime] = {}
    reserved_finalization_iterations = 2

    def _retrieval_cache_key(name: str, kwargs: Mapping[str, Any]) -> str:
        normalized: dict[str, Any] = {"tool": name}
        for key in ("dataset_id", "record_id", "hops"):
            if key in kwargs:
                normalized[key] = kwargs[key]
        if name == "get_case_subgraph":
            normalized.setdefault("hops", 2)
        return json.dumps(normalized, sort_keys=True, default=str)

    def _compact_validation(result: Any) -> Any:
        if not isinstance(result, dict):
            return result
        compact = dict(result)
        compact["warnings"] = [str(item)[:500] for item in (result.get("warnings") or [])][:5]
        diagnostics = []
        for item in (result.get("diagnostics") or [])[:10]:
            if isinstance(item, dict):
                diagnostics.append(
                    {
                        "code": item.get("code"),
                        "message": str(item.get("message", ""))[:500],
                        "claim_id": item.get("claim_id"),
                        "severity": item.get("severity"),
                    }
                )
            else:
                diagnostics.append(item)
        compact["diagnostics"] = diagnostics
        compact["verified_claim_ids"] = list(result.get("verified_claim_ids") or [])[:50]
        return compact

    def _budgeted_executor(name: str, executor: Callable[..., Any]) -> Callable[..., Any]:
        nonlocal retrieval_calls, validation_calls, validation_failures

        def run(**kwargs: Any) -> Any:
            nonlocal retrieval_calls, validation_calls, validation_failures
            if name in RETRIEVAL_TOOL_NAMES:
                runtime_ref = runtime_holder.get("runtime")
                if (
                    runtime_ref is not None
                    and runtime_ref.remaining_iterations < reserved_finalization_iterations
                ):
                    return {
                        "error": (
                            "Retrieval skipped: remaining iteration budget is reserved for "
                            "validation and finalization."
                        ),
                        "budget_exhausted": True,
                        "tool": name,
                    }
                cache_key = _retrieval_cache_key(name, kwargs)
                if cache_key in retrieval_cache:
                    cached = copy.deepcopy(retrieval_cache[cache_key])
                    if isinstance(cached, dict):
                        cached["cached_duplicate_call"] = True
                    return cached
                retrieval_calls += 1
                if retrieval_calls > max_retrieval:
                    return {
                        "error": f"Retrieval budget exhausted ({max_retrieval} calls).",
                        "budget_exhausted": True,
                        "tool": name,
                    }
                payload = executor(**kwargs)
                retrieval_cache[cache_key] = copy.deepcopy(payload)
                retrieved.add(name)
                return payload
            if name == COMPILE_TOOL_NAME:
                missing = sorted(RETRIEVAL_TOOL_NAMES - retrieved)
                if missing:
                    return {
                        "error": f"Retrieve the evidence first: {', '.join(missing)}.",
                        "tool": name,
                    }
                draft = executor(**kwargs)["report"]
                draft_hash = compute_report_hash(draft)
                if draft_hash is None:
                    raise ProviderConfigError("The compiled report has no hash.")
                compiled[draft_hash] = draft
                return _compiled_summary(draft, draft_hash)
            if name == "validate_investigation_report":
                named = kwargs.get("report")
                if isinstance(named, dict) and set(named) == {"report_hash"}:
                    draft = compiled.get(str(named["report_hash"]).strip())
                    if draft is None:
                        return {
                            "error": "Unknown report_hash. Call compile_grounded_report first.",
                            "tool": name,
                        }
                    kwargs = {**kwargs, "report": copy.deepcopy(draft)}
                report_hash = compute_report_hash(kwargs.get("report"))
                if validation_failures >= max_revisions:
                    return _compact_validation(
                        _bound_validation_failure(
                            dataset_id=clean_dataset,
                            record_id=clean_record,
                            report_hash=report_hash,
                            source="llm_tool",
                            reason=(
                                f"Revision budget exhausted ({max_revisions} failed attempts). "
                                "No further revision attempts are allowed."
                            ),
                            executed=False,
                        )
                    )
                validation_calls += 1
                if validation_calls > max_validation:
                    return _compact_validation(
                        _bound_validation_failure(
                            dataset_id=clean_dataset,
                            record_id=clean_record,
                            report_hash=report_hash,
                            source="llm_tool",
                            reason=(
                                f"Validation budget exhausted ({max_validation} calls). "
                                "No further validation attempts are allowed."
                            ),
                            executed=False,
                        )
                    )
                raw_result = executor(**kwargs)
                bound_result = _bind_validation_result(
                    raw_result,
                    dataset_id=clean_dataset,
                    record_id=clean_record,
                    report_hash=report_hash,
                    source="llm_tool",
                )
                if not bound_result.get("passed", False):
                    validation_failures += 1
                return _compact_validation(bound_result)
            return executor(**kwargs)

        return run

    executors = {
        name: _budgeted_executor(name, executor)
        for name, executor in raw_executors.items()
    }
    started = time.perf_counter()

    if not _provider_available(provider):
        reason = f"provider '{provider.provider_name}' is unavailable or lacks tool calling"
        if fallback_allowed:
            return _build_deterministic_result(
                provider=provider,
                dataset_id=clean_dataset,
                record_id=clean_record,
                settings=settings,
                reason=reason,
                started=started,
            )
        raise ProviderConfigError(
            f"SAR ReAct agent cannot run: {reason}. Enable deterministic fallback "
            "or start a tool-calling provider."
        )

    bound_tools = [
        ReActTool(definition=definition, executor=executors[definition.name])
        for definition in _build_tool_definitions()
        if definition.name in executors
    ]
    def _final_answer_validator(content: str | None) -> str | None:
        _parsed, parse_ok = _parse_final_answer(content, compiled)
        if not parse_ok:
            return (
                "final answer must be a complete InvestigationReport JSON object; "
                "call validate_investigation_report and return only the validated JSON"
            )
        return None

    runtime = ReActRuntime(
        provider=provider,
        tools=bound_tools,
        max_iterations=max_total,
        compact_observations=True,
        max_observation_list_items=2,
        max_observation_string_chars=200,
        final_answer_validator=_final_answer_validator,
    )
    runtime_holder["runtime"] = runtime
    result = None
    for _attempt in range(2):
        candidate = runtime.run(
            system_prompt=_build_system_prompt(),
            user_message=_build_user_prompt(clean_dataset, clean_record),
        )
        result = candidate
        if candidate.status != "provider_error":
            break
        error_text = (candidate.error_message or "").lower()
        if "tool_use_failed" not in error_text and "failed to parse tool call" not in error_text:
            break

    if result.status == "provider_error":
        if fallback_allowed:
            return _build_deterministic_result(
                provider=provider,
                dataset_id=clean_dataset,
                record_id=clean_record,
                settings=settings,
                reason=result.error_message or "provider error",
                started=started,
            )
        raise ProviderConfigError(
            f"SAR ReAct agent provider error: {result.error_message or 'unknown error'}"
        )

    parsed_report, parse_ok = _parse_final_answer(result.final_answer, compiled)
    if not parse_ok or parsed_report is None:
        parsed_report = None
        parse_ok = False
    final_report_hash = compute_report_hash(parsed_report) if parse_ok else None
    validation_result: dict[str, Any] | None = None
    validation_source: str | None = None
    revalidation_required = False
    revalidation_reason: str | None = None
    saw_llm_validation = False
    if parse_ok and final_report_hash is not None:
        for step in reversed(result.steps):
            for observation in reversed(step.tool_calls):
                if (
                    observation.tool_name == "validate_investigation_report"
                    and observation.status == "ok"
                ):
                    saw_llm_validation = True
                    if validation_matches_binding(
                        observation.observation,
                        report_hash=final_report_hash,
                        dataset_id=clean_dataset,
                        record_id=clean_record,
                    ):
                        validation_result = observation.observation
                        validation_source = "llm_tool"
                        break
            if validation_result is not None:
                break

    post_loop_validation_executed = False
    if parse_ok and final_report_hash is not None and validation_result is None:
        post_loop_validation_executed = True
        revalidation_required = True
        revalidation_reason = (
            "report_hash_mismatch_or_invalid_binding"
            if saw_llm_validation
            else "no_matching_validation"
        )
        try:
            raw_validation = executors["validate_investigation_report"](
                dataset_id=clean_dataset,
                record_id=clean_record,
                report=parsed_report,
            )
        except Exception as exc:
            raw_validation = _bound_validation_failure(
                dataset_id=clean_dataset,
                record_id=clean_record,
                report_hash=final_report_hash,
                source="post_loop_validation",
                reason=f"Validation could not be completed: {type(exc).__name__}: {exc}",
            )
        validation_result = _bind_validation_result(
            raw_validation,
            dataset_id=clean_dataset,
            record_id=clean_record,
            report_hash=final_report_hash,
            source="post_loop_validation",
        )
        validation_source = "post_loop_validation"
    elif parse_ok and final_report_hash is None:
        revalidation_reason = "report_hash_missing"

    validated = bool(
        parse_ok
        and final_report_hash is not None
        and validation_result is not None
        and validation_result.get("passed") is True
        and validation_matches_binding(
            validation_result,
            report_hash=final_report_hash,
            dataset_id=clean_dataset,
            record_id=clean_record,
        )
    )

    if post_loop_validation_executed:
        validation_status = "ok" if validated else "error"
        execution_trace = [step.model_dump(mode="json") for step in result.steps]
        execution_trace.append(
            {
                "iteration": result.iterations,
                "decision_summary": "System post-loop validation executed.",
                "tool_calls": [
                    {
                        "tool_name": "validate_investigation_report",
                        "status": validation_status,
                        "arguments": {
                            "dataset_id": clean_dataset,
                            "record_id": clean_record,
                        },
                        "observation": validation_result,
                    }
                ],
                "assistant_content": None,
                "executor": "system",
                "source": "post_loop_validation",
                "validation_source": "post_loop_validation",
                "tool_name": "validate_investigation_report",
                "status": validation_status,
                "validation_result": validation_result,
                "report_hash": final_report_hash,
                "dataset_id": clean_dataset,
                "record_id": clean_record,
                "validation_outcome": "passed" if validated else "failed",
                "revalidation_required": True,
                "revalidation_reason": revalidation_reason,
                "diagnostics": (validation_result or {}).get("diagnostics"),
            }
        )
    else:
        execution_trace = [step.model_dump(mode="json") for step in result.steps]

    validation_binding = {
        "source": validation_source,
        "report_hash": final_report_hash,
        "dataset_id": clean_dataset,
        "record_id": clean_record,
        "outcome": (
            ("passed" if validated else "failed")
            if parse_ok
            else "not_validated"
        ),
        "passed": validated,
        "revalidation_required": post_loop_validation_executed,
        "revalidation_reason": revalidation_reason,
    }

    if result.status == "max_iterations":
        final_status = (
            "invalid_final_answer"
            if result.final_answer_rejections and result.final_answer is None
            else "max_iterations"
        )
    elif not parse_ok:
        final_status = "invalid_final_answer"
    elif validated:
        final_status = "completed"
    else:
        final_status = "validation_failed"

    limitations: list[str] = []
    if not parse_ok and result.status == "completed":
        limitations.append(
            "The final model answer was not a valid InvestigationReport JSON object."
        )
    if result.status == "max_iterations":
        limitations.append("ReAct loop stopped at the maximum iteration limit.")
    if validation_result is not None and not validated:
        warnings = validation_result.get("warnings") or []
        if warnings:
            limitations.append(f"Validation failed: {'; '.join(str(w) for w in warnings[:3])}")

    return SarReActResult(
        record_id=clean_record,
        dataset_id=clean_dataset,
        final_report=parsed_report if (parse_ok and validated) else None,
        validation_result=validation_result,
        final_status=final_status,
        execution_trace=execution_trace,
        decision_summary=_decision_summary(result),
        provider=result.provider,
        requested_provider=provider.provider_name,
        actual_provider=result.provider,
        model=result.model,
        requested_model=str(provider.model or result.model),
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        iterations=result.iterations,
        deterministic_fallback_used=False,
        fallback_reason=None,
        validated=validated,
        validation_binding=validation_binding,
    )
