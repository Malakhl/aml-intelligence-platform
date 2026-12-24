"""Regression tests for SAR ReAct completion gate, retrieval dedupe, and validation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    LLMCompletionMetadata,
    ToolCall,
    ToolCallFunction,
    ToolChoice,
    ToolCompletionResult,
)
from agents.sar_react_agent import (
    SarReActResult,
    _build_system_prompt,
    _build_tool_definitions,
    _build_user_prompt,
    run_sar_react_agent,
)
from agents.verifier import compute_report_hash
from core.config import Settings
from core.exceptions import ProviderConfigError

RECORD = "ps_" + "a" * 64 + "_0000003_1234567890abcdef"


def _settings(**overrides: Any) -> Settings:
    values = {"sar_agent_max_iterations": 4}
    values.update(overrides)
    return Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2], **values)


def _metadata(**overrides: Any) -> LLMCompletionMetadata:
    values = {
        "provider": "fake_sar",
        "model": "fake-sar-model",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "latency_ms": 1.0,
        "finish_reason": "tool_calls",
    }
    values.update(overrides)
    return LLMCompletionMetadata(**values)


def _tool_result(calls: Sequence[tuple[str, dict[str, Any]]], *, prefix: str = "call") -> ToolCompletionResult:
    return ToolCompletionResult(
        content=None,
        tool_calls=[
            ToolCall(id=f"{prefix}_{i}", function=ToolCallFunction(name=name, arguments=args))
            for i, (name, args) in enumerate(calls)
        ],
        metadata=_metadata(),
    )


def _final_result(content: str) -> ToolCompletionResult:
    return ToolCompletionResult(
        content=content,
        tool_calls=[],
        metadata=_metadata(finish_reason="stop"),
    )


class _ScriptedProvider(BaseLLMProvider):
    provider_name = "fake_sar"
    supports_tool_calling = True
    model = "fake-sar-model"

    def __init__(self, script: Sequence[Any]) -> None:
        self.script = list(script)
        self.calls: list[list[ConversationMessage]] = []

    def is_available(self) -> bool:
        return True

    def complete_structured(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("SAR ReAct agent must use complete_with_tools")

    def complete_with_tools(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Any],
        tool_choice: str | ToolChoice | dict[str, Any] | None = None,
    ) -> ToolCompletionResult:
        del tools, tool_choice
        self.calls.append(list(messages))
        index = min(len(self.calls) - 1, len(self.script) - 1)
        step = self.script[index]
        if isinstance(step, Exception):
            raise step
        return step


class _Recorder:
    def __init__(self, *, passes: bool = True) -> None:
        self.passes = passes
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.validate_calls = 0
        self.validated_reports: list[Any] = []

    def get_case_subgraph(self, dataset_id: str, record_id: str, hops: int = 2) -> dict[str, Any]:
        self.calls.append(
            ("get_case_subgraph", {"dataset_id": dataset_id, "record_id": record_id, "hops": hops})
        )
        return {
            "dataset_id": dataset_id,
            "nodes": [{"id": "n1"}],
            "edges": [{"id": "e1"}],
            "graph_ontology": "account_transfer_network",
        }

    def get_shap_explanation(self, dataset_id: str, record_id: str) -> dict[str, Any]:
        self.calls.append(
            ("get_shap_explanation", {"dataset_id": dataset_id, "record_id": record_id})
        )
        return {
            "dataset_id": dataset_id,
            "risk_score": 90.0,
            "model_run_id": "run_1",
            "top_attributions": [],
        }

    def detect_aml_patterns(self, dataset_id: str, record_id: str) -> dict[str, Any]:
        self.calls.append(
            ("detect_aml_patterns", {"dataset_id": dataset_id, "record_id": record_id})
        )
        return {
            "dataset_id": dataset_id,
            "pattern_counts": {"LAYERING": 1},
            "patterns_detected": [],
            "disclaimer": "heuristic only",
        }

    def validate_investigation_report(self, dataset_id: str, record_id: str, report: Any) -> dict[str, Any]:
        self.calls.append(
            ("validate_investigation_report", {"dataset_id": dataset_id, "record_id": record_id})
        )
        self.validate_calls += 1
        self.validated_reports.append(report)
        passed = self.passes
        return {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report),
            "passed": passed,
            "warnings": [] if passed else ["report failed validation"],
            "diagnostics": [],
            "verified_claim_ids": ["claim_1"] if passed else [],
            "grounding_passed": passed,
        }

    def executors(self) -> dict[str, Callable[..., Any]]:
        return {
            "get_case_subgraph": self.get_case_subgraph,
            "get_shap_explanation": self.get_shap_explanation,
            "detect_aml_patterns": self.detect_aml_patterns,
            "validate_investigation_report": self.validate_investigation_report,
        }


def _valid_report() -> dict[str, Any]:
    from agents.state import (
        EvidenceReference,
        GroundedClaim,
        InvestigationReport,
        RecommendedStepItem,
        SentenceClaimBinding,
        StructuredProposition,
        TypologyMappingItem,
    )

    proposition = StructuredProposition(
        subject_id=RECORD,
        predicate="HAS_RISK_SCORE",
        operator="==",
        value=90.0,
    )
    evidence = EvidenceReference(record_id=RECORD, source_path="risk_score", expected_value=90.0)
    claim = GroundedClaim(
        claim_id="c_risk",
        section="executive_summary",
        proposition=proposition,
        evidence_refs=[evidence],
        rendered_statement="Record has risk score 90.",
    )
    typology_claim = GroundedClaim(
        claim_id="c_typ",
        section="typology_mapping",
        proposition=proposition,
        evidence_refs=[evidence],
        rendered_statement="Record has risk score 90.",
    )
    next_claim = GroundedClaim(
        claim_id="c_next",
        section="recommended_next_steps",
        proposition=proposition,
        evidence_refs=[evidence],
        rendered_statement="Record has risk score 90.",
    )
    report = InvestigationReport(
        executive_summary="Grounded SAR draft.",
        summary_claims=[claim],
        typology_mapping=[
            TypologyMappingItem(
                typology_id="NO_TYPOLOGY_MATCH",
                typology_label="No configured typology matched",
                rationale="Record has risk score 90.",
                supporting_claim_ids=["c_risk"],
            )
        ],
        typology_claims=[typology_claim],
        recommended_next_steps=[
            RecommendedStepItem(
                action_code="MONITOR",
                instruction="Record has risk score 90.",
                supporting_claim_ids=["c_risk"],
            )
        ],
        next_step_claims=[next_claim],
        sentence_bindings=[
            SentenceClaimBinding(
                section="executive_summary",
                sentence_index=0,
                text="Record has risk score 90.",
                supporting_claim_ids=["c_risk"],
            )
        ],
        limitations_and_uncertainty="Dataset and pattern disclaimers apply.",
        benign_alternatives=["Possible legitimate transfer."],
        pattern_summary={"LAYERING": 0},
    )
    return report.model_dump(mode="json")


def _run(
    script: Sequence[Any],
    *,
    recorder: _Recorder | None = None,
    **kwargs: Any,
):
    rec = recorder or _Recorder()
    provider = _ScriptedProvider(script)
    settings = kwargs.pop("settings", None) or _settings()
    result = run_sar_react_agent(
        "paysim",
        RECORD,
        settings=settings,
        provider=provider,
        tool_executors=rec.executors(),
        **kwargs,
    )
    return result, rec, provider


def test_plain_text_final_answer_is_rejected_and_cannot_complete() -> None:
    result, rec, provider = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result("Investigation complete. The record has a high risk score."),
        ],
        max_iterations=4,
        settings=_settings(sar_agent_max_iterations=4),
    )
    assert result.validated is False
    assert result.final_status != "completed"
    assert result.final_report is None
    assert rec.validate_calls == 0
    assert any(
        "rejected" in str(step.get("decision_summary", "")).lower()
        for step in result.execution_trace
    )
    assert len(provider.calls) == 4


def test_plain_text_rejection_then_validated_json_completes() -> None:
    report = _valid_report()
    rec = _Recorder()
    result, _, provider = _run(
        [
            _final_result("Plain text summary that is not JSON."),
            _tool_result(
                [
                    (
                        "validate_investigation_report",
                        {"dataset_id": "paysim", "record_id": RECORD, "report": report},
                    )
                ]
            ),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
        settings=_settings(sar_agent_max_iterations=5),
    )
    assert result.final_status == "completed"
    assert result.validated is True
    assert result.final_report == report
    assert rec.validate_calls == 1
    assert result.validation_binding is not None
    assert result.validation_binding["source"] == "llm_tool"
    assert len(provider.calls) == 3
    assert "rejected" in str(result.execution_trace[0]["decision_summary"]).lower()


def test_missing_validation_tool_call_still_runs_mandatory_system_gate() -> None:
    report = _valid_report()
    failed_rec = _Recorder(passes=False)
    result, rec, _ = _run([_final_result(json.dumps(report))], recorder=failed_rec)
    assert result.final_status == "validation_failed"
    assert result.validated is False
    assert result.final_report is None
    assert rec.validate_calls == 1
    assert result.validation_binding is not None
    assert result.validation_binding["source"] == "post_loop_validation"
    assert result.validation_binding["passed"] is False

    passing_rec = _Recorder()
    result_ok, rec_ok, _ = _run([_final_result(json.dumps(report))], recorder=passing_rec)
    assert result_ok.final_status == "completed"
    assert result_ok.validated is True
    assert rec_ok.validate_calls == 1
    assert result_ok.validation_binding is not None
    assert result_ok.validation_binding["source"] == "post_loop_validation"


def test_retrieval_budget_exhaustion_does_not_block_validation_or_completion() -> None:
    report = _valid_report()
    rec = _Recorder()
    result, _, provider = _run(
        [
            _tool_result(
                [
                    ("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD, "hops": 1}),
                    ("get_shap_explanation", {"dataset_id": "paysim", "record_id": RECORD}),
                    ("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD}),
                ]
            ),
            _tool_result(
                [
                    (
                        "validate_investigation_report",
                        {"dataset_id": "paysim", "record_id": RECORD, "report": report},
                    )
                ]
            ),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
        max_iterations=8,
        settings=_settings(sar_agent_max_retrieval_calls=2),
    )
    assert result.final_status == "completed"
    assert result.validated is True
    assert result.final_report == report
    executed_retrievals = [
        name
        for name, _ in rec.calls
        if name in {"get_case_subgraph", "get_shap_explanation", "detect_aml_patterns"}
    ]
    assert len(executed_retrievals) == 2
    budget_observation = result.execution_trace[0]["tool_calls"][2]["observation"]
    assert "Retrieval budget exhausted" in str(budget_observation.get("error"))
    assert "budget_exhausted" in budget_observation
    assert rec.validate_calls == 1
    assert len(provider.calls) == 3


def test_duplicate_retrieval_calls_are_cached_without_budget_use() -> None:
    report = _valid_report()
    rec = _Recorder()
    duplicate_call = {"dataset_id": "paysim", "record_id": RECORD}
    result, _, _ = _run(
        [
            _tool_result([("get_case_subgraph", duplicate_call)]),
            _tool_result([("get_case_subgraph", duplicate_call)]),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
        max_iterations=6,
        settings=_settings(sar_agent_max_retrieval_calls=1),
    )
    retrieval_calls = [name for name, _ in rec.calls if name == "get_case_subgraph"]
    assert len(retrieval_calls) == 1
    duplicate_observation = result.execution_trace[1]["tool_calls"][0]["observation"]
    assert duplicate_observation.get("cached_duplicate_call") is True
    assert result.final_status == "completed"
    assert result.validated is True
    assert rec.validate_calls == 1


def test_retrieval_cannot_consume_iterations_reserved_for_validation() -> None:
    report = _valid_report()
    rec = _Recorder()
    result, _, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _tool_result([("get_shap_explanation", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
        max_iterations=3,
        settings=_settings(sar_agent_max_retrieval_calls=8),
    )
    executed_retrievals = [
        name for name, _ in rec.calls if name in {"get_case_subgraph", "get_shap_explanation"}
    ]
    assert executed_retrievals == ["get_case_subgraph"]
    second_observation = result.execution_trace[1]["tool_calls"][0]["observation"]
    assert "reserved" in str(second_observation.get("error")).lower()
    assert result.final_status == "completed"
    assert result.validated is True
    assert rec.validate_calls == 1


def test_invalid_investigation_report_structures_are_rejected() -> None:
    for invalid_answer in (
        "Plain text report.",
        json.dumps({"error": "Unable to complete investigation."}),
        json.dumps({"executive_summary": "Incomplete report."}),
    ):
        rec = _Recorder()
        result, _, _ = _run(
            [_final_result(invalid_answer)],
            recorder=rec,
            settings=_settings(sar_agent_max_iterations=2),
        )
        assert result.validated is False
        assert result.final_status == "invalid_final_answer"
        assert result.final_report is None
        assert rec.validate_calls == 0
        assert result.validation_result is None
        assert result.validation_binding is not None
        assert result.validation_binding["outcome"] == "not_validated"
        assert result.validation_binding["report_hash"] is None


def test_sha256_binding_is_set_only_after_successful_validation() -> None:
    report = _valid_report()
    expected_hash = compute_report_hash(report)
    assert expected_hash is not None

    passed_rec = _Recorder(passes=True)
    ok_result, _, _ = _run([_final_result(json.dumps(report))], recorder=passed_rec)
    assert ok_result.validated is True
    assert ok_result.validation_binding is not None
    assert ok_result.validation_binding["passed"] is True
    assert ok_result.validation_binding["report_hash"] == expected_hash
    assert ok_result.validation_result is not None
    assert ok_result.validation_result["passed"] is True
    assert ok_result.validation_result["report_hash"] == expected_hash
    assert compute_report_hash(passed_rec.validated_reports[0]) == expected_hash

    failed_rec = _Recorder(passes=False)
    failed_result, _, _ = _run([_final_result(json.dumps(report))], recorder=failed_rec)
    assert failed_result.validated is False
    assert failed_result.final_report is None
    assert failed_result.validation_binding is not None
    assert failed_result.validation_binding["passed"] is False
    assert failed_result.validation_binding["outcome"] == "failed"


def test_persistence_rejected_when_validation_fails(tmp_path: Path, monkeypatch: Any) -> None:
    import agents.aml_tools as aml_tools
    import agents.sar_react_agent as sar_module

    failed_result = SarReActResult(
        record_id=RECORD,
        dataset_id="paysim",
        final_report=None,
        validation_result={"passed": False, "warnings": ["validation failed"]},
        final_status="validation_failed",
        execution_trace=[],
        decision_summary="validation failed",
        provider="fake_sar",
        requested_provider="fake_sar",
        model="fake-sar-model",
        latency_ms=1.0,
        iterations=2,
        deterministic_fallback_used=False,
        validated=False,
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": None,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "failed",
            "passed": False,
            "revalidation_required": True,
            "revalidation_reason": "no_matching_validation",
        },
    )
    monkeypatch.setattr(sar_module, "run_sar_react_agent", lambda *args, **kwargs: failed_result)
    monkeypatch.setattr(aml_tools, "create_llm_provider", lambda settings: SimpleNamespace())
    db_path = tmp_path / "hardening_failed.db"
    payload = aml_tools.run_sar_investigation(
        "paysim",
        RECORD,
        mode="react",
        settings=_settings(sqlite_db_path=db_path),
        persist=True,
    )
    assert payload["validated"] is False
    assert payload["final_report"] is None
    assert payload["persisted"] is False
    assert payload["persistence_error"] == "report_not_validated"
    assert not db_path.exists()


def test_successful_validated_sar_react_completion() -> None:
    report = _valid_report()
    rec = _Recorder()
    result, _, provider = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _tool_result([("get_shap_explanation", {"dataset_id": "paysim", "record_id": RECORD})]),
            _tool_result([("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD})]),
            _tool_result(
                [
                    (
                        "validate_investigation_report",
                        {"dataset_id": "paysim", "record_id": RECORD, "report": report},
                    )
                ]
            ),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
        max_iterations=8,
        settings=_settings(sar_agent_max_iterations=8),
    )
    assert result.final_status == "completed"
    assert result.validated is True
    assert result.final_report == report
    assert result.deterministic_fallback_used is False
    assert result.validation_binding is not None
    assert result.validation_binding["passed"] is True
    assert result.validation_binding["source"] == "llm_tool"
    assert result.validation_binding["report_hash"] == compute_report_hash(report)
    assert rec.validate_calls == 1
    assert len(provider.calls) == 5


def test_provider_failure_fallback_is_explicit_and_not_completed(monkeypatch: Any) -> None:
    import agents.sar_react_agent as sar_module

    report = _valid_report()

    def fake_run(
        dataset_id: str,
        record_id: str,
        *,
        mode: str,
        settings: Any,
        persist: bool = True,
    ) -> dict[str, Any]:
        assert persist is False
        return {"final_report": report}

    def fake_validate(dataset_id: str, record_id: str, report_arg: Any, *, settings: Any = None) -> dict[str, Any]:
        return {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report_arg),
            "passed": True,
            "warnings": [],
            "diagnostics": [],
            "verified_claim_ids": ["claim_1"],
            "grounding_passed": True,
        }

    monkeypatch.setattr(sar_module, "run_sar_investigation", fake_run)
    monkeypatch.setattr(sar_module, "validate_investigation_report", fake_validate)
    result, _, _ = _run([ProviderConfigError("simulated provider outage")])
    assert result.final_status == "deterministic_fallback"
    assert result.final_status != "completed"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.fallback_reason is not None
    assert "simulated provider outage" in result.fallback_reason


def test_sar_prompts_and_tool_descriptions_stay_compact_without_weakening_contract() -> None:
    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt("paysim", RECORD)
    assert len(system_prompt) <= 1000
    assert len(user_prompt) <= 250
    assert "validate_investigation_report" in system_prompt
    assert "passed=true" in system_prompt
    assert "plain-text" in system_prompt.lower()
    assert "validate" in user_prompt.lower()
    assert RECORD in user_prompt
    for field in (
        "executive_summary",
        "summary_claims",
        "typology_mapping",
        "typology_claims",
        "recommended_next_steps",
        "next_step_claims",
        "sentence_bindings",
        "limitations_and_uncertainty",
        "benign_alternatives",
        "pattern_summary",
        "evidence_refs",
        "HAS_RISK_SCORE",
        "ESCALATE_STR_REVIEW",
    ):
        assert field in system_prompt

    tools = [definition.to_openai_tool() for definition in _build_tool_definitions()]
    descriptions = {
        tool["function"]["name"]: tool["function"]["description"] for tool in tools
    }
    assert set(descriptions) == {
        "get_case_subgraph",
        "get_shap_explanation",
        "detect_aml_patterns",
        "compile_grounded_report",
        "validate_investigation_report",
    }
    for description in descriptions.values():
        assert 20 <= len(description) <= 180
    assert sum(len(item) for item in descriptions.values()) <= 600
    validate_tool = next(
        tool for tool in tools if tool["function"]["name"] == "validate_investigation_report"
    )
    params = validate_tool["function"]["parameters"]
    assert params["additionalProperties"] is False
    assert set(params["required"]) == {"dataset_id", "record_id", "report"}
    assert "InvestigationReport" in params["properties"]["report"]["description"]


def test_real_groq_execution_metadata_is_distinct_from_fallback() -> None:
    report = _valid_report()
    rec = _Recorder()
    validation_step = ToolCompletionResult(
        content=None,
        tool_calls=[
            ToolCall(
                id="call_validate",
                function=ToolCallFunction(
                    name="validate_investigation_report",
                    arguments={
                        "dataset_id": "paysim",
                        "record_id": RECORD,
                        "report": report,
                    },
                ),
            )
        ],
        metadata=_metadata(provider="groq", model="openai/gpt-oss-120b"),
    )
    final_step = ToolCompletionResult(
        content=json.dumps(report),
        tool_calls=[],
        metadata=_metadata(
            provider="groq",
            model="openai/gpt-oss-120b",
            finish_reason="stop",
        ),
    )
    provider = _ScriptedProvider([validation_step, final_step])
    provider.provider_name = "groq"
    provider.model = "openai/gpt-oss-120b"
    result = run_sar_react_agent(
        "paysim",
        RECORD,
        settings=_settings(sar_agent_max_iterations=4),
        provider=provider,
        tool_executors=rec.executors(),
    )
    assert result.final_status == "completed"
    assert result.deterministic_fallback_used is False
    assert result.provider == "groq"
    assert result.requested_provider == "groq"
    assert result.model == "openai/gpt-oss-120b"
    assert result.requested_model == "openai/gpt-oss-120b"


def test_fallback_metadata_keeps_requested_groq_model_separate(monkeypatch: Any) -> None:
    import agents.sar_react_agent as sar_module

    report = _valid_report()

    def fake_run(dataset_id: str, record_id: str, *, mode: str, settings: Any) -> dict[str, Any]:
        return {"final_report": report}

    def fake_validate(
        dataset_id: str, record_id: str, report_arg: Any, *, settings: Any = None
    ) -> dict[str, Any]:
        return {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report_arg),
            "passed": True,
            "warnings": [],
            "diagnostics": [],
            "verified_claim_ids": ["claim_1"],
            "grounding_passed": True,
        }

    monkeypatch.setattr(sar_module, "run_sar_investigation", fake_run)
    monkeypatch.setattr(sar_module, "validate_investigation_report", fake_validate)
    rec = _Recorder()
    provider = _ScriptedProvider([ProviderConfigError("Groq HTTP 429 (rate limit)")])
    provider.provider_name = "groq"
    provider.model = "openai/gpt-oss-120b"
    result = run_sar_react_agent(
        "paysim",
        RECORD,
        settings=_settings(),
        provider=provider,
        tool_executors=rec.executors(),
    )
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.model == "deterministic"
    assert result.requested_provider == "groq"
    assert result.requested_model == "openai/gpt-oss-120b"
    assert "openai/gpt-oss-120b" not in str(result.provider)


def test_react_payload_exposes_actual_and_requested_model(
    monkeypatch: Any, tmp_path: Path
) -> None:
    import agents.aml_tools as aml_tools
    import agents.sar_react_agent as sar_module

    fallback_result = SarReActResult(
        record_id=RECORD,
        dataset_id="paysim",
        final_report=None,
        validation_result={"passed": False, "warnings": ["not validated"]},
        final_status="validation_failed",
        execution_trace=[],
        decision_summary="validation failed",
        provider="deterministic",
        requested_provider="groq",
        model="deterministic",
        requested_model="openai/gpt-oss-120b",
        latency_ms=1.0,
        iterations=0,
        deterministic_fallback_used=True,
        validated=False,
        validation_binding={
            "source": "deterministic_fallback",
            "report_hash": None,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "not_validated",
            "passed": False,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    monkeypatch.setattr(sar_module, "run_sar_react_agent", lambda *args, **kwargs: fallback_result)
    monkeypatch.setattr(aml_tools, "create_llm_provider", lambda settings: SimpleNamespace())
    payload = aml_tools.run_sar_investigation(
        "paysim",
        RECORD,
        mode="react",
        settings=_settings(sqlite_db_path=tmp_path / "metadata.db"),
        persist=False,
    )
    assert payload["provider"] == "deterministic"
    assert payload["model"] == "deterministic"
    assert payload["requested_provider"] == "groq"
    assert payload["requested_model"] == "openai/gpt-oss-120b"
