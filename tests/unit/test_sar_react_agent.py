"""Phase C2 tests for the SAR Generator ReAct Agent."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import pytest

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
    SAR_AGENT_TOOL_NAMES,
    SarReActResult,
    run_sar_react_agent,
    validation_matches_binding,
)
from agents.verifier import compute_report_hash
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.enums import DatasetId, RiskTier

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

    def __init__(self, script: Sequence[Any], *, available: bool = True) -> None:
        self.script = list(script)
        self.available = available
        self.calls: list[list[ConversationMessage]] = []

    def is_available(self) -> bool:
        return self.available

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
        if callable(step):
            return step(messages)
        return step


class _Recorder:
    def __init__(self, dataset_id: str = "paysim", record_id: str = RECORD) -> None:
        self.dataset_id = dataset_id
        self.record_id = record_id
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.validate_calls = 0

    def get_case_subgraph(self, dataset_id: str, record_id: str, hops: int = 2) -> dict[str, Any]:
        self.calls.append(("get_case_subgraph", {"dataset_id": dataset_id, "record_id": record_id, "hops": hops}))
        return {"dataset_id": dataset_id, "nodes": [{"id": "n1"}], "edges": [{"id": "e1"}], "graph_ontology": "account_transfer_network"}

    def get_shap_explanation(self, dataset_id: str, record_id: str) -> dict[str, Any]:
        self.calls.append(("get_shap_explanation", {"dataset_id": dataset_id, "record_id": record_id}))
        return {"dataset_id": dataset_id, "risk_score": 90.0, "model_run_id": "run_1", "top_attributions": []}

    def detect_aml_patterns(self, dataset_id: str, record_id: str) -> dict[str, Any]:
        self.calls.append(("detect_aml_patterns", {"dataset_id": dataset_id, "record_id": record_id}))
        return {"dataset_id": dataset_id, "pattern_counts": {"LAYERING": 1}, "patterns_detected": [], "disclaimer": "heuristic only"}

    def validate_investigation_report(self, dataset_id: str, record_id: str, report: Any) -> dict[str, Any]:
        self.calls.append(("validate_investigation_report", {"dataset_id": dataset_id, "record_id": record_id}))
        self.validate_calls += 1
        passed = self.validate_calls >= 2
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


def _run(script: Sequence[Any], *, dataset_id: str = "paysim", record_id: str = RECORD, recorder: _Recorder | None = None, available: bool = True, **kwargs: Any):
    rec = recorder or _Recorder(dataset_id, record_id)
    provider = _ScriptedProvider(script, available=available)
    result = run_sar_react_agent(
        dataset_id,
        record_id,
        settings=_settings(),
        provider=provider,
        tool_executors=rec.executors(),
        **kwargs,
    )
    return result, rec, provider


def test_dynamic_tool_selection_and_trace() -> None:
    result, rec, provider = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD, "hops": 2})]),
            _tool_result([("get_shap_explanation", {"dataset_id": "paysim", "record_id": RECORD})]),
            _tool_result([("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result("{}"),
        ],
        max_iterations=5,
    )
    assert result.final_status == "invalid_final_answer"
    assert len(result.execution_trace) == 5
    assert len(provider.calls) == 5
    names = [call[0] for call in rec.calls]
    assert "get_case_subgraph" in names
    assert "get_shap_explanation" in names
    assert "detect_aml_patterns" in names
    assert result.execution_trace[0]["tool_calls"][0]["arguments"]["dataset_id"] == "paysim"


def test_missing_evidence_retrieval_is_recorded() -> None:
    result, rec, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result("{}"),
        ]
    )
    assert any(call[0] == "get_case_subgraph" for call in rec.calls)
    assert result.execution_trace[0]["tool_calls"][0]["status"] == "ok"


def test_validator_failure_then_revision() -> None:
    valid_report = _valid_report()
    result, rec, provider = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _tool_result([("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": {"executive_summary": "bad"}})]),
            _final_result(json.dumps(valid_report)),
        ]
    )
    assert result.final_status in {"completed", "validation_failed", "invalid_final_answer"}
    assert any(call[0] == "validate_investigation_report" for call in rec.calls)
    assert len(provider.calls) == 3


def test_maximum_iteration_handling() -> None:
    loop = _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})])
    result, _, provider = _run([loop], max_iterations=2)
    assert result.final_status == "max_iterations"
    assert result.deterministic_fallback_used is False
    assert len(result.execution_trace) == 2
    assert len(provider.calls) == 2


def test_invalid_tool_arguments_rejected() -> None:
    result, rec, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim"})]),
            _final_result("{}"),
        ]
    )
    first = result.execution_trace[0]["tool_calls"][0]
    assert first["status"] == "error"
    assert "record_id" in first["error"]
    assert "get_case_subgraph" not in [call[0] for call in rec.calls]


def test_dataset_isolation() -> None:
    for dataset_id in ("paysim", "elliptic"):
        rec = _Recorder(dataset_id, RECORD)
        result, _, _ = _run(
            [
                _tool_result([(name, {"dataset_id": dataset_id, "record_id": RECORD}) for name in ("get_case_subgraph", "get_shap_explanation")]),
                _final_result("{}"),
            ],
            dataset_id=dataset_id,
            recorder=rec,
        )
        assert {call[1]["dataset_id"] for call in rec.calls} == {dataset_id}
        assert result.dataset_id == dataset_id


def test_cross_dataset_tool_access_denied() -> None:
    result, rec, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "elliptic", "record_id": RECORD})]),
            _final_result("{}"),
        ],
        dataset_id="paysim",
    )
    first = result.execution_trace[0]["tool_calls"][0]
    assert first["status"] == "error"
    assert "Cross-dataset" in first["error"]
    assert "get_case_subgraph" not in [call[0] for call in rec.calls]


def test_groq_unavailable_fallback() -> None:
    result, rec, provider = _run([_final_result("{}")], available=False)
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert provider.calls == []
    assert "get_case_subgraph" not in [call[0] for call in rec.calls]


def test_in_loop_provider_error_fallback() -> None:
    result, _, _ = _run([ProviderConfigError("simulated outage")])
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.fallback_reason is not None
    assert "simulated outage" in result.fallback_reason


def test_execution_trace_contains_decision_and_tokens() -> None:
    result, _, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(json.dumps(_valid_report())),
        ]
    )
    assert result.execution_trace[0]["decision_summary"].startswith("Selected")
    assert result.prompt_tokens == 20
    assert result.iterations == 2
    assert result.provider == "fake_sar"


def test_evidence_grounding_does_not_claim_success_without_validation() -> None:
    result, _, _ = _run([_final_result("{}")])
    assert result.validated is False
    assert result.validation_result is None or result.validation_result.get("passed") is not True


def test_backward_compatible_existing_workflow() -> None:
    from agents.aml_tools import run_sar_investigation

    # Smoke import and signature only; do not run heavy workflow in unit test.
    assert callable(run_sar_investigation)
    assert "mode" in run_sar_investigation.__code__.co_varnames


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


class _AlwaysValidRecorder(_Recorder):
    def validate_investigation_report(self, dataset_id: str, record_id: str, report: Any) -> dict[str, Any]:
        self.calls.append(("validate_investigation_report", {"dataset_id": dataset_id, "record_id": record_id}))
        self.validate_calls += 1
        return {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report),
            "passed": True,
            "warnings": [],
            "diagnostics": [],
            "verified_claim_ids": ["claim_1"],
            "grounding_passed": True,
        }


def test_post_loop_validation_runs_once_for_valid_report() -> None:
    valid_report = _valid_report()
    result, rec, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(json.dumps(valid_report)),
        ],
        recorder=_AlwaysValidRecorder(),
    )
    assert result.final_status == "completed"
    assert result.validated is True
    assert rec.validate_calls == 1


def test_already_validated_report_is_not_validated_twice() -> None:
    valid_report = _valid_report()
    result, rec, _ = _run(
        [
            _tool_result(
                [
                    ("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": valid_report}),
                ]
            ),
            _final_result(json.dumps(valid_report)),
        ],
        recorder=_AlwaysValidRecorder(),
    )
    assert result.final_status == "completed"
    assert result.validated is True
    assert rec.validate_calls == 1


def test_failed_validation_is_not_returned_as_validated() -> None:
    valid_report = _valid_report()
    result, rec, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(json.dumps(valid_report)),
        ]
    )
    assert result.final_status == "validation_failed"
    assert result.validated is False
    assert rec.validate_calls == 1


def test_invalid_error_json_is_rejected_without_validation() -> None:
    result, rec, _ = _run([_final_result(json.dumps({"error": "Unable to complete investigation."}))])
    assert result.final_status == "invalid_final_answer"
    assert result.validated is False
    assert result.final_report is None
    assert rec.validate_calls == 0


def test_system_post_loop_validation_creates_trace_event() -> None:
    valid_report = _valid_report()
    result, rec, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(json.dumps(valid_report)),
        ],
        recorder=_AlwaysValidRecorder(),
    )
    assert result.final_status == "completed"
    assert rec.validate_calls == 1
    assert len(result.execution_trace) == 3
    event = result.execution_trace[-1]
    assert event["executor"] == "system"
    assert event["source"] == "post_loop_validation"
    assert event["tool_name"] == "validate_investigation_report"
    assert event["tool_calls"][0]["tool_name"] == "validate_investigation_report"


def test_llm_validation_remains_distinguishable_without_duplicate_event() -> None:
    valid_report = _valid_report()
    result, rec, _ = _run(
        [
            _tool_result(
                [
                    ("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": valid_report}),
                ]
            ),
            _final_result(json.dumps(valid_report)),
        ],
        recorder=_AlwaysValidRecorder(),
    )
    assert result.final_status == "completed"
    assert rec.validate_calls == 1
    assert len(result.execution_trace) == 2
    assert all(event.get("source") != "post_loop_validation" for event in result.execution_trace)
    validator_events = [
        call for step in result.execution_trace for call in step.get("tool_calls", [])
        if call.get("tool_name") == "validate_investigation_report"
    ]
    assert len(validator_events) == 1


def test_post_loop_validation_preserves_provider_metadata_and_diagnostics() -> None:
    valid_report = _valid_report()
    result, rec, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(json.dumps(valid_report)),
        ]
    )
    assert result.final_status == "validation_failed"
    assert result.provider == "fake_sar"
    assert result.requested_provider == "fake_sar"
    assert result.execution_trace[-1]["executor"] == "system"
    assert result.execution_trace[-1]["validation_result"]["passed"] is False


def test_sar_agent_tool_names() -> None:
    assert SAR_AGENT_TOOL_NAMES == (
        "get_case_subgraph",
        "get_shap_explanation",
        "detect_aml_patterns",
        "compile_grounded_report",
        "validate_investigation_report",
    )


# --- Validation integrity regression tests ---

OTHER_RECORD = "ps_" + "b" * 64 + "_0000009_ffffffffffffffff"


def _report_variant(executive_summary: str) -> dict[str, Any]:
    report = _valid_report()
    report["executive_summary"] = executive_summary
    return report


class _BindingRecorder(_Recorder):
    """Validator mock that records exact reports and can simulate binding faults."""

    def __init__(
        self,
        *,
        dataset_id: str = "paysim",
        record_id: str = RECORD,
        pass_fn: Callable[[str, str, Any], bool] | None = None,
        result_dataset_id: str | None = None,
        result_record_id: str | None = None,
        result_passed: bool | None = None,
    ) -> None:
        super().__init__(dataset_id, record_id)
        self.pass_fn = pass_fn or (lambda _ds, _rec, _report: True)
        self.result_dataset_id = result_dataset_id
        self.result_record_id = result_record_id
        self.result_passed = result_passed
        self.validated_reports: list[Any] = []

    def validate_investigation_report(self, dataset_id: str, record_id: str, report: Any) -> dict[str, Any]:
        self.calls.append(("validate_investigation_report", {"dataset_id": dataset_id, "record_id": record_id}))
        self.validate_calls += 1
        self.validated_reports.append(report)
        passed = (
            self.result_passed
            if self.result_passed is not None
            else bool(self.pass_fn(dataset_id, record_id, report))
        )
        return {
            "dataset_id": self.result_dataset_id if self.result_dataset_id is not None else dataset_id,
            "record_id": self.result_record_id if self.result_record_id is not None else record_id,
            "report_hash": compute_report_hash(report),
            "passed": passed,
            "warnings": [] if passed else ["report failed validation"],
            "diagnostics": [],
            "verified_claim_ids": ["claim_1"] if passed else [],
            "grounding_passed": passed,
        }


def test_report_a_validated_then_report_b_returned_forces_revalidation() -> None:
    report_a = _valid_report()
    report_b = _report_variant("Report B returned after validating report A.")
    hash_a = compute_report_hash(report_a)
    hash_b = compute_report_hash(report_b)
    assert hash_a is not None and hash_b is not None and hash_a != hash_b

    rec = _BindingRecorder(pass_fn=lambda _ds, _rec, report: compute_report_hash(report) == hash_a)
    result, _, _ = _run(
        [
            _tool_result(
                [("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": report_a})]
            ),
            _final_result(json.dumps(report_b)),
        ],
        recorder=rec,
    )
    assert rec.validate_calls == 2
    assert compute_report_hash(rec.validated_reports[0]) == hash_a
    assert compute_report_hash(rec.validated_reports[1]) == hash_b
    assert result.final_status == "validation_failed"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_binding is not None
    assert result.validation_binding["report_hash"] == hash_b
    assert result.validation_binding["source"] == "post_loop_validation"
    assert result.validation_binding["revalidation_required"] is True
    assert result.validation_binding["outcome"] == "failed"
    event = result.execution_trace[-1]
    assert event["source"] == "post_loop_validation"
    assert event["validation_source"] == "post_loop_validation"
    assert event["report_hash"] == hash_b
    assert event["revalidation_required"] is True
    assert event["validation_outcome"] == "failed"


def test_llm_validation_success_then_changed_final_answer_is_revalidated() -> None:
    report_a = _valid_report()
    report_b = _report_variant("Changed final answer after LLM validation passed.")
    hash_b = compute_report_hash(report_b)

    rec = _BindingRecorder()
    result, _, _ = _run(
        [
            _tool_result(
                [("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": report_a})]
            ),
            _final_result(json.dumps(report_b)),
        ],
        recorder=rec,
    )
    assert rec.validate_calls == 2
    assert result.final_status == "completed"
    assert result.validated is True
    assert result.validation_binding is not None
    assert result.validation_binding["source"] == "post_loop_validation"
    assert result.validation_binding["report_hash"] == hash_b
    assert result.validation_binding["revalidation_required"] is True
    event = result.execution_trace[-1]
    assert event["validation_source"] == "post_loop_validation"
    assert event["report_hash"] == hash_b
    assert event["dataset_id"] == "paysim"
    assert event["record_id"] == RECORD
    assert event["validation_outcome"] == "passed"


def test_identical_report_reuses_validation_only_with_matching_binding() -> None:
    report = _valid_report()
    report_hash = compute_report_hash(report)
    assert report_hash is not None

    rec = _BindingRecorder()
    result, _, _ = _run(
        [
            _tool_result(
                [("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": report})]
            ),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
    )
    assert rec.validate_calls == 1
    assert result.final_status == "completed"
    assert result.validated is True
    assert result.validation_binding == {
        "source": "llm_tool",
        "report_hash": report_hash,
        "dataset_id": "paysim",
        "record_id": RECORD,
        "outcome": "passed",
        "passed": True,
        "revalidation_required": False,
        "revalidation_reason": None,
    }
    assert result.validation_result is not None
    assert result.validation_result["report_hash"] == report_hash
    assert result.validation_result["dataset_id"] == "paysim"
    assert result.validation_result["record_id"] == RECORD
    assert result.validation_result["validation_source"] == "llm_tool"
    assert result.validation_result["validation_binding_verified"] is True
    validator_events = [
        call
        for step in result.execution_trace
        for call in step.get("tool_calls", [])
        if call.get("tool_name") == "validate_investigation_report"
    ]
    assert len(validator_events) == 1
    observation = validator_events[0]["observation"]
    assert observation["report_hash"] == report_hash
    assert observation["dataset_id"] == "paysim"
    assert observation["record_id"] == RECORD
    assert observation["validation_source"] == "llm_tool"
    assert observation["passed"] is True


def test_validation_for_another_record_in_same_dataset_is_rejected() -> None:
    report = _valid_report()
    rec = _BindingRecorder(result_record_id=OTHER_RECORD)
    result, _, _ = _run(
        [
            _tool_result(
                [("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": report})]
            ),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
    )
    assert rec.validate_calls == 2
    assert result.final_status == "validation_failed"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_result is not None
    assert result.validation_result["passed"] is False
    assert result.validation_result["record_id"] == RECORD
    assert any("binding mismatch" in str(w).lower() for w in result.validation_result.get("warnings", []))


def test_llm_validation_tool_call_for_another_record_is_denied() -> None:
    report = _valid_report()
    rec = _BindingRecorder()
    result, _, _ = _run(
        [
            _tool_result(
                [("validate_investigation_report", {"dataset_id": "paysim", "record_id": OTHER_RECORD, "report": report})]
            ),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
    )
    first = result.execution_trace[0]["tool_calls"][0]
    assert first["status"] == "error"
    assert "Cross-record" in first["error"]
    assert rec.validate_calls == 1
    assert rec.calls[0][1] == {"dataset_id": "paysim", "record_id": RECORD}
    assert result.final_status == "completed"


def test_validation_for_another_dataset_is_rejected() -> None:
    report = _valid_report()
    rec = _BindingRecorder(result_dataset_id="elliptic")
    result, _, _ = _run(
        [
            _tool_result(
                [("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": report})]
            ),
            _final_result(json.dumps(report)),
        ],
        recorder=rec,
    )
    assert result.final_status == "validation_failed"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_result is not None
    assert result.validation_result["passed"] is False
    assert result.validation_result["dataset_id"] == "paysim"
    assert any("binding mismatch" in str(w).lower() for w in result.validation_result.get("warnings", []))


def test_missing_report_hash_validation_binding_is_rejected() -> None:
    report_hash = compute_report_hash(_valid_report())
    assert report_hash is not None
    valid = {
        "dataset_id": "paysim",
        "record_id": RECORD,
        "report_hash": report_hash,
        "validation_binding_verified": True,
        "passed": True,
    }
    assert validation_matches_binding(valid, report_hash=report_hash, dataset_id="paysim", record_id=RECORD) is True
    without_hash = {k: v for k, v in valid.items() if k != "report_hash"}
    assert validation_matches_binding(without_hash, report_hash=report_hash, dataset_id="paysim", record_id=RECORD) is False
    assert validation_matches_binding(valid, report_hash=None, dataset_id="paysim", record_id=RECORD) is False
    assert validation_matches_binding({**valid, "report_hash": "0" * 64}, report_hash=report_hash, dataset_id="paysim", record_id=RECORD) is False
    assert validation_matches_binding({**valid, "dataset_id": "elliptic"}, report_hash=report_hash, dataset_id="paysim", record_id=RECORD) is False
    assert validation_matches_binding({**valid, "record_id": OTHER_RECORD}, report_hash=report_hash, dataset_id="paysim", record_id=RECORD) is False
    without_verified = {k: v for k, v in valid.items() if k != "validation_binding_verified"}
    assert validation_matches_binding(without_verified, report_hash=report_hash, dataset_id="paysim", record_id=RECORD) is False


def test_validation_failure_returns_validation_failed_with_bound_hash() -> None:
    report = _valid_report()
    report_hash = compute_report_hash(report)
    assert report_hash is not None
    rec = _BindingRecorder(result_passed=False)
    result, _, _ = _run([_final_result(json.dumps(report))], recorder=rec)
    assert rec.validate_calls == 1
    assert result.final_status == "validation_failed"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_binding is not None
    assert result.validation_binding["report_hash"] == report_hash
    assert result.validation_binding["outcome"] == "failed"
    assert result.validation_binding["revalidation_required"] is True
    assert result.validation_result is not None
    assert result.validation_result["report_hash"] == report_hash
    assert result.validation_result["passed"] is False
    event = result.execution_trace[-1]
    assert event["validation_outcome"] == "failed"
    assert event["revalidation_required"] is True


def test_invalid_final_report_has_no_accepted_result_or_validation() -> None:
    rec = _BindingRecorder()
    result, _, _ = _run(
        [_final_result(json.dumps({"executive_summary": "Incomplete report."}))],
        recorder=rec,
    )
    assert rec.validate_calls == 0
    assert result.final_status == "invalid_final_answer"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_result is None
    assert result.validation_binding is not None
    assert result.validation_binding["outcome"] == "not_validated"
    assert result.validation_binding["report_hash"] is None


def test_post_loop_validation_uses_parsed_final_report_not_previous_draft() -> None:
    report_a = _valid_report()
    report_b = _report_variant("Final parsed report B for post-loop validation.")
    hash_a = compute_report_hash(report_a)
    hash_b = compute_report_hash(report_b)
    rec = _BindingRecorder()
    result, _, _ = _run(
        [
            _tool_result(
                [("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": report_a})]
            ),
            _final_result(json.dumps(report_b)),
        ],
        recorder=rec,
    )
    assert rec.validate_calls == 2
    assert compute_report_hash(rec.validated_reports[0]) == hash_a
    assert compute_report_hash(rec.validated_reports[1]) == hash_b
    assert result.validation_result is not None
    assert result.validation_result["report_hash"] == hash_b


def test_deterministic_fallback_applies_binding_rules(monkeypatch: Any) -> None:
    import agents.sar_react_agent as sar_module

    report = _valid_report()
    report_hash = compute_report_hash(report)
    assert report_hash is not None
    calls: list[tuple[str, str, Any]] = []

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

    def fake_validate_mismatch(dataset_id: str, record_id: str, report_arg: Any, *, settings: Any = None) -> dict[str, Any]:
        calls.append((dataset_id, record_id, report_arg))
        return {
            "dataset_id": "elliptic",
            "record_id": record_id,
            "report_hash": compute_report_hash(report_arg),
            "passed": True,
            "warnings": [],
            "diagnostics": [],
            "verified_claim_ids": ["claim_1"],
            "grounding_passed": True,
        }

    monkeypatch.setattr(sar_module, "run_sar_investigation", fake_run)
    monkeypatch.setattr(sar_module, "validate_investigation_report", fake_validate_mismatch)
    result, _, _ = _run([_final_result("{}")], available=False)
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert len(calls) == 1
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_binding is not None
    assert result.validation_binding["source"] == "deterministic_fallback"
    assert result.validation_binding["report_hash"] == report_hash
    assert result.validation_binding["outcome"] == "failed"
    assert result.validation_result is not None
    assert result.validation_result["passed"] is False

    def fake_validate_ok(dataset_id: str, record_id: str, report_arg: Any, *, settings: Any = None) -> dict[str, Any]:
        calls.append((dataset_id, record_id, report_arg))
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

    monkeypatch.setattr(sar_module, "validate_investigation_report", fake_validate_ok)
    result_ok, _, _ = _run([_final_result("{}")], available=False)
    assert result_ok.final_status == "deterministic_fallback"
    assert result_ok.validated is True
    assert result_ok.final_report is not None
    assert result_ok.validation_binding is not None
    assert result_ok.validation_binding["outcome"] == "passed"
    assert result_ok.validation_result is not None
    assert result_ok.validation_result["report_hash"] == report_hash
    assert result_ok.validation_result["dataset_id"] == "paysim"
    assert result_ok.validation_result["record_id"] == RECORD


# --- Wrapper consistency and persistence tests ---

def _fake_assessment(
    risk_tier: str = "CRITICAL",
    *,
    model_run_id: str = "paysim_test_run",
) -> Any:
    return SimpleNamespace(
        record_id=RECORD,
        dataset_id=DatasetId.PAYSIM,
        risk_score=90.0,
        risk_tier=RiskTier(risk_tier),
        model_run_id=model_run_id,
        subgraph=object(),
    )


def _fake_rubric() -> Any:
    from agents.rubric_evaluator import SarQualityRubric

    return SarQualityRubric(
        cites_focal_record_and_score=1,
        separates_raw_evidence_from_narrative=1,
        includes_benign_alternatives=1,
        includes_mandatory_non_proof_disclaimer=1,
        zero_ground_truth_leakage=1,
        verifier_grounding_passed=1,
        evaluation_mode="deterministic_rubric",
        criterion_notes={"note": "test rubric"},
    )


def _react_result(
    *,
    final_report: dict[str, Any] | None,
    validated: bool,
    final_status: str = "completed",
    execution_trace: list[dict[str, Any]] | None = None,
    validation_result: dict[str, Any] | None = None,
    validation_binding: dict[str, Any] | None = None,
    deterministic_fallback_used: bool = False,
    fallback_reason: str | None = None,
    iterations: int = 2,
    provider: str = "fake_sar",
) -> SarReActResult:
    report_hash = compute_report_hash(final_report) if final_report is not None else None
    if validation_binding is None:
        validation_binding = {
            "source": "post_loop_validation",
            "report_hash": report_hash,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed" if validated else "failed",
            "passed": validated,
            "revalidation_required": False,
            "revalidation_reason": None,
        }
    if validation_result is not None:
        defaults = validation_binding if isinstance(validation_binding, dict) else {}
        enriched = dict(validation_result)
        enriched.setdefault("report_hash", defaults.get("report_hash", report_hash))
        enriched.setdefault("dataset_id", defaults.get("dataset_id", "paysim"))
        enriched.setdefault("record_id", defaults.get("record_id", RECORD))
        enriched.setdefault("validation_source", defaults.get("source") or "post_loop_validation")
        enriched.setdefault(
            "validation_binding_verified", bool(defaults.get("passed", validated))
        )
        validation_result = enriched
    return SarReActResult(
        record_id=RECORD,
        dataset_id="paysim",
        final_report=final_report if validated else None,
        validation_result=validation_result,
        final_status=final_status,
        execution_trace=execution_trace or [],
        decision_summary="test decision",
        provider=provider,
        requested_provider="fake_sar",
        model="fake-sar-model",
        prompt_tokens=10,
        completion_tokens=5,
        latency_ms=2.0,
        iterations=iterations,
        deterministic_fallback_used=deterministic_fallback_used,
        fallback_reason=fallback_reason,
        validated=validated,
        validation_binding=validation_binding,
    )


def _patch_react_wrapper(
    monkeypatch: Any,
    *,
    react_result: SarReActResult,
    assessment: Any | None = None,
    rubric_calls: list[dict[str, Any]] | None = None,
) -> Any:
    import agents.aml_tools as aml_tools
    import agents.sar_react_agent as sar_module

    monkeypatch.setattr(sar_module, "run_sar_react_agent", lambda *args, **kwargs: react_result)
    monkeypatch.setattr(aml_tools, "create_llm_provider", lambda settings: object())
    fake_assessment = assessment or _fake_assessment()
    monkeypatch.setattr(
        aml_tools,
        "_score_case_with_track",
        lambda *args, **kwargs: fake_assessment,
    )
    monkeypatch.setattr(
        aml_tools,
        "detect_graph_patterns",
        lambda *args, **kwargs: SimpleNamespace(
            pattern_counts={},
            disclaimer="heuristic only",
        ),
    )
    rubric = _fake_rubric()

    def fake_evaluate_sar_rubric(**kwargs: Any) -> Any:
        if rubric_calls is not None:
            rubric_calls.append(kwargs)
        return rubric

    monkeypatch.setattr(aml_tools, "evaluate_sar_rubric", fake_evaluate_sar_rubric)
    return aml_tools


def test_react_wrapper_recommended_action_is_policy_derived(monkeypatch: Any, tmp_path: Path) -> None:
    report = _valid_report()
    report["recommended_next_steps"][0]["action_code"] = "ESCALATE_STR_REVIEW"
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={
            "passed": True,
            "warnings": [],
            "model_run_id": "run_x",
            "grounding_passed": True,
        },
    )
    aml_tools = _patch_react_wrapper(
        monkeypatch,
        react_result=react_result,
        assessment=_fake_assessment("CRITICAL"),
    )
    settings = _settings(sqlite_db_path=tmp_path / "react.db")
    payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=settings, persist=False
    )
    assert payload["validated"] is True
    assert payload["recommended_action"] == "ESCALATE_STR_REVIEW"
    assert payload["recommended_action"] != "MONITOR"
    assert payload["final_status"] == react_result.final_status
    assert payload["provider"] == react_result.provider
    assert payload["requested_provider"] == react_result.requested_provider
    assert payload["deterministic_fallback_used"] == react_result.deterministic_fallback_used
    assert payload["fallback_reason"] == react_result.fallback_reason
    assert payload["final_report"] == react_result.final_report
    assert payload["validation_binding"] == react_result.validation_binding


def test_react_wrapper_rubric_matches_validated_report_presence(
    monkeypatch: Any, tmp_path: Path
) -> None:
    report = _valid_report()
    rubric_calls: list[dict[str, Any]] = []
    validated_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={"passed": True, "warnings": []},
    )
    aml_tools = _patch_react_wrapper(
        monkeypatch, react_result=validated_result, rubric_calls=rubric_calls
    )
    settings = _settings(sqlite_db_path=tmp_path / "rubric.db")
    ok_payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=settings, persist=False
    )
    assert ok_payload["rubric"] is not None
    assert ok_payload["rubric"]["rubric_score"] == 6
    assert ok_payload["rubric"]["max_score"] == 6
    assert len(rubric_calls) == 1
    assert rubric_calls[0]["report"] == report
    assert rubric_calls[0]["grounding_verified"] is True

    failed_result = _react_result(
        final_report=None,
        validated=False,
        final_status="validation_failed",
        validation_result={"passed": False, "warnings": ["bad"]},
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
    rubric_calls.clear()
    _patch_react_wrapper(
        monkeypatch, react_result=failed_result, rubric_calls=rubric_calls
    )
    failed_payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=settings, persist=False
    )
    assert failed_payload["validated"] is False
    assert failed_payload["rubric"] is None
    assert failed_payload["recommended_action"] is None
    assert failed_payload["final_report"] is None
    assert rubric_calls == []


def test_react_wrapper_retry_count_and_reflection_trace_from_revalidation(
    monkeypatch: Any, tmp_path: Path
) -> None:
    report = _valid_report()
    report_hash = compute_report_hash(report)
    assert report_hash is not None
    validation_result = {
        "passed": True,
        "warnings": [],
        "report_hash": report_hash,
        "dataset_id": "paysim",
        "record_id": RECORD,
        "validation_source": "post_loop_validation",
        "model_run_id": "run_1",
    }
    execution_trace = [
        {
            "iteration": 1,
            "decision_summary": "Validated draft A.",
            "assistant_content": None,
            "tool_calls": [
                {
                    "tool_name": "validate_investigation_report",
                    "status": "ok",
                    "arguments": {"dataset_id": "paysim", "record_id": RECORD},
                    "observation": {
                        "passed": True,
                        "warnings": [],
                        "report_hash": "a" * 64,
                        "dataset_id": "paysim",
                        "record_id": RECORD,
                        "validation_source": "llm_tool",
                        "diagnostics": [],
                    },
                }
            ],
        },
        {
            "iteration": 2,
            "decision_summary": "System post-loop validation executed.",
            "assistant_content": None,
            "source": "post_loop_validation",
            "validation_source": "post_loop_validation",
            "report_hash": report_hash,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "validation_outcome": "passed",
            "revalidation_required": True,
            "revalidation_reason": "report_hash_mismatch_or_invalid_binding",
            "tool_calls": [
                {
                    "tool_name": "validate_investigation_report",
                    "status": "ok",
                    "arguments": {"dataset_id": "paysim", "record_id": RECORD},
                    "observation": validation_result,
                }
            ],
        },
    ]
    react_result = _react_result(
        final_report=report,
        validated=True,
        execution_trace=execution_trace,
        validation_result=validation_result,
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": report_hash,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": True,
            "revalidation_reason": "report_hash_mismatch_or_invalid_binding",
        },
        iterations=2,
    )
    aml_tools = _patch_react_wrapper(monkeypatch, react_result=react_result)
    settings = _settings(sqlite_db_path=tmp_path / "trace.db")
    payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=settings, persist=False
    )
    assert payload["retry_count"] == 1
    assert len(payload["reflection_trace"]) == 2
    first, second = payload["reflection_trace"]
    assert first["validation_source"] == "llm_tool"
    assert first["outcome"] == "passed"
    assert first["report_hash"] == "a" * 64
    assert second["validation_source"] == "post_loop_validation"
    assert second["report_hash"] == report_hash
    assert second["outcome"] == "passed"
    assert second["revalidation_required"] is True
    assert second["revalidation_reason"] == "report_hash_mismatch_or_invalid_binding"


def test_react_wrapper_persistence_sets_persisted_accurately(
    monkeypatch: Any, tmp_path: Path
) -> None:
    from storage.repositories import InvestigationRepository

    report = _valid_report()
    report["recommended_next_steps"][0]["action_code"] = "ESCALATE_STR_REVIEW"
    validation_result = {
        "passed": True,
        "warnings": [],
        "model_run_id": "run_persist",
        "grounding_passed": True,
    }
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result=validation_result,
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": compute_report_hash(report),
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    aml_tools = _patch_react_wrapper(
        monkeypatch,
        react_result=react_result,
        assessment=_fake_assessment("CRITICAL", model_run_id="run_persist"),
    )
    db_path = tmp_path / "persist.db"
    settings = _settings(sqlite_db_path=db_path)
    aml_tools.initialize_database(db_path)
    repo = InvestigationRepository(db_path)
    repo.save_investigation(
        investigation_id="legacy_det_1",
        dataset_id=DatasetId.PAYSIM,
        record_id=RECORD,
        model_run_id="legacy_run",
        execution_mode="deterministic_fallback",
        status="COMPLETED",
        grounding_verified=True,
        grounding_warnings=[],
        recommended_action="MONITOR",
        final_report=report,
        traces=[
            {
                "agent_name": "legacy_agent",
                "iteration": 1,
                "input_digest": {},
                "output_payload": {},
                "latency_ms": 1.0,
            }
        ],
    )
    legacy_before = repo.get_investigation("legacy_det_1")

    payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=settings, persist=True
    )
    assert payload["persisted"] is True
    saved = repo.get_investigation(payload["investigation_id"])
    assert saved is not None
    assert saved["recommended_action"] == "ESCALATE_STR_REVIEW"
    assert saved["execution_mode"] == "llm"
    assert saved["status"] == "COMPLETED"
    assert saved["grounding_verified"] is True
    assert saved["final_report"] == report
    assert saved["traces"]
    assert saved["reflection_trace"]
    assert repo.get_investigation("legacy_det_1") == legacy_before

    disabled_db = tmp_path / "disabled.db"
    disabled_payload = aml_tools.run_sar_investigation(
        "paysim",
        RECORD,
        mode="react",
        settings=_settings(sqlite_db_path=disabled_db),
        persist=False,
    )
    assert disabled_payload["persisted"] is False
    assert not disabled_db.exists()

    class _FailingRepo:
        def __init__(self, path: Path) -> None:
            self.path = path

        def save_investigation(self, **kwargs: Any) -> Any:
            raise RuntimeError("simulated database failure")

    monkeypatch.setattr(aml_tools, "InvestigationRepository", _FailingRepo)
    failed_payload = aml_tools.run_sar_investigation(
        "paysim",
        RECORD,
        mode="react",
        settings=_settings(sqlite_db_path=tmp_path / "failing.db"),
        persist=True,
    )
    assert failed_payload["persisted"] is False
    assert failed_payload["investigation_id"].startswith("sar_react_paysim_")


def test_run_sar_investigation_deterministic_mode_unchanged(
    monkeypatch: Any, tmp_path: Path
) -> None:
    from agents.providers.deterministic import DeterministicLLMProvider

    import agents.aml_tools as aml_tools

    report = _valid_report()
    rubric = _fake_rubric()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        aml_tools, "_score_case_with_track", lambda *args, **kwargs: _fake_assessment()
    )
    monkeypatch.setattr(
        aml_tools,
        "detect_graph_patterns",
        lambda *args, **kwargs: SimpleNamespace(
            pattern_counts={},
            disclaimer="heuristic only",
        ),
    )

    def fake_run_investigation(assessment: Any, **kwargs: Any) -> dict[str, Any]:
        captured["provider"] = kwargs.get("provider")
        captured["persist"] = kwargs.get("persist")
        return {
            "investigation_id": "inv_det_1",
            "dataset_id": "paysim",
            "record_id": RECORD,
            "execution_mode": "deterministic_fallback",
            "status": "COMPLETED",
            "grounding_verified": True,
            "grounding_warnings": [],
            "retry_count": 0,
            "recommended_action": "MONITOR",
            "reflection_trace": [{"iteration": 1}],
            "final_report": report,
        }

    monkeypatch.setattr(aml_tools, "run_investigation", fake_run_investigation)
    monkeypatch.setattr(aml_tools, "evaluate_sar_rubric", lambda **kwargs: rubric)
    payload = aml_tools.run_sar_investigation(
        "paysim",
        RECORD,
        mode="deterministic",
        settings=_settings(sqlite_db_path=tmp_path / "det.db"),
    )
    assert isinstance(captured["provider"], DeterministicLLMProvider)
    assert captured["persist"] is True
    assert payload == {
        "investigation_id": "inv_det_1",
        "dataset_id": "paysim",
        "record_id": RECORD,
        "execution_mode": "deterministic_fallback",
        "status": "COMPLETED",
        "grounding_verified": True,
        "grounding_warnings": [],
        "retry_count": 0,
        "recommended_action": "MONITOR",
        "reflection_trace": [{"iteration": 1}],
        "rubric": rubric.model_dump(mode="json"),
        "final_report": report,
    }
    assert "sar_agent_mode" not in payload
    assert "validation_binding" not in payload


# --- Fix 3: validation binding and persistence hardening ---


def test_bind_validation_result_rejects_missing_raw_report_hash() -> None:
    from agents.sar_react_agent import _bind_validation_result

    expected = "a" * 64
    bound = _bind_validation_result(
        {"dataset_id": "paysim", "record_id": RECORD, "passed": True},
        dataset_id="paysim",
        record_id=RECORD,
        report_hash=expected,
        source="llm_tool",
    )
    assert bound["passed"] is False
    assert bound["validation_binding_verified"] is False
    assert any("no original report hash" in w for w in bound["warnings"])


def test_bind_validation_result_rejects_mismatched_raw_report_hash() -> None:
    from agents.sar_react_agent import _bind_validation_result

    expected = "a" * 64
    forged = "b" * 64
    bound = _bind_validation_result(
        {
            "dataset_id": "paysim",
            "record_id": RECORD,
            "report_hash": forged,
            "passed": True,
        },
        dataset_id="paysim",
        record_id=RECORD,
        report_hash=expected,
        source="llm_tool",
    )
    assert bound["passed"] is False
    assert bound["validation_binding_verified"] is False
    assert bound["report_hash"] == expected
    assert bound["raw_report_hash"] == forged
    assert any("different report hash" in w for w in bound["warnings"])


def test_bind_validation_result_accepts_matching_raw_report_hash() -> None:
    from agents.sar_react_agent import _bind_validation_result

    report = _valid_report()
    report_hash = compute_report_hash(report)
    assert report_hash is not None
    bound = _bind_validation_result(
        {
            "dataset_id": "paysim",
            "record_id": RECORD,
            "report_hash": report_hash,
            "passed": True,
        },
        dataset_id="paysim",
        record_id=RECORD,
        report_hash=report_hash,
        source="llm_tool",
    )
    assert bound["passed"] is True
    assert bound["validation_binding_verified"] is True
    assert bound["report_hash"] == report_hash
    assert bound["raw_report_hash"] == report_hash


class _WrongHashRecorder(_BindingRecorder):
    """Validator mock that returns a raw report hash for a different report."""

    def validate_investigation_report(
        self, dataset_id: str, record_id: str, report: Any
    ) -> dict[str, Any]:
        self.calls.append(
            ("validate_investigation_report", {"dataset_id": dataset_id, "record_id": record_id})
        )
        self.validate_calls += 1
        self.validated_reports.append(report)
        return {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": "0" * 64,
            "passed": True,
            "warnings": [],
            "diagnostics": [],
            "verified_claim_ids": ["claim_1"],
            "grounding_passed": True,
        }


def test_validation_with_forged_hash_is_never_accepted() -> None:
    report = _valid_report()
    result, rec, _ = _run(
        [
            _tool_result(
                [("validate_investigation_report", {"dataset_id": "paysim", "record_id": RECORD, "report": report})]
            ),
            _final_result(json.dumps(report)),
        ],
        recorder=_WrongHashRecorder(),
    )
    assert rec.validate_calls == 2
    assert result.validated is False
    assert result.final_report is None
    assert result.final_status == "validation_failed"
    assert result.validation_result is not None
    assert result.validation_result["passed"] is False
    assert result.validation_result["validation_binding_verified"] is False
    assert any("different report hash" in w for w in result.validation_result["warnings"])
    assert result.validation_binding is not None
    assert result.validation_binding["report_hash"] == compute_report_hash(report)


def test_budget_rejected_validation_call_is_marked_not_executed() -> None:
    report = _valid_report()
    rec = _BindingRecorder()
    provider = _ScriptedProvider([_final_result(json.dumps(report))])
    result = run_sar_react_agent(
        "paysim",
        RECORD,
        settings=_settings(sar_agent_max_revisions=0),
        provider=provider,
        tool_executors=rec.executors(),
    )
    assert rec.validate_calls == 0
    observation = result.execution_trace[-1]["tool_calls"][0]["observation"]
    assert observation["executed"] is False
    assert result.validated is False
    assert result.validation_binding is not None
    assert result.validation_binding["revalidation_required"] is True


def test_retry_count_counts_only_executed_validations(monkeypatch: Any, tmp_path: Path) -> None:
    report = _valid_report()
    report_hash = compute_report_hash(report)
    assert report_hash is not None

    def _call(executed: bool, passed: bool) -> dict[str, Any]:
        return {
            "tool_name": "validate_investigation_report",
            "status": "ok",
            "arguments": {"dataset_id": "paysim", "record_id": RECORD},
            "observation": {
                "passed": passed,
                "executed": executed,
                "warnings": [] if passed else ["Validation budget exhausted (3 calls)."],
                "report_hash": report_hash,
                "dataset_id": "paysim",
                "record_id": RECORD,
                "validation_source": "llm_tool",
                "diagnostics": [],
            },
        }

    execution_trace = [
        {"iteration": 1, "tool_calls": [_call(False, False)]},
        {"iteration": 2, "tool_calls": [_call(True, False)]},
        {"iteration": 3, "tool_calls": [_call(True, True)]},
    ]
    react_result = _react_result(
        final_report=report,
        validated=True,
        execution_trace=execution_trace,
        validation_result={"passed": True, "warnings": []},
        iterations=3,
    )
    aml_tools = _patch_react_wrapper(monkeypatch, react_result=react_result)
    payload = aml_tools.run_sar_investigation(
        "paysim",
        RECORD,
        mode="react",
        settings=_settings(sqlite_db_path=tmp_path / "retry.db"),
        persist=False,
    )
    assert payload["retry_count"] == 1
    assert [event["executed"] for event in payload["reflection_trace"]] == [False, True, True]


def test_react_wrapper_uses_full_uuid_investigation_id(
    monkeypatch: Any, tmp_path: Path
) -> None:
    report = _valid_report()
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={"passed": True, "warnings": []},
    )
    aml_tools = _patch_react_wrapper(monkeypatch, react_result=react_result)
    payload = aml_tools.run_sar_investigation(
        "paysim",
        RECORD,
        mode="react",
        settings=_settings(sqlite_db_path=tmp_path / "uuid.db"),
        persist=False,
    )
    investigation_id = payload["investigation_id"]
    assert investigation_id.startswith("sar_react_paysim_")
    suffix = investigation_id.rsplit("_", 1)[1]
    assert len(suffix) == 32
    assert uuid.UUID(suffix).version == 4


def test_unverified_report_is_not_persisted(monkeypatch: Any, tmp_path: Path) -> None:
    report = _valid_report()
    db_path = tmp_path / "unverified.db"
    aml_tools = _patch_react_wrapper(
        monkeypatch,
        react_result=_react_result(
            final_report=report,
            validated=True,
            validation_result={"passed": True, "warnings": []},
            validation_binding={
                "source": "post_loop_validation",
                "report_hash": "0" * 64,
                "dataset_id": "paysim",
                "record_id": RECORD,
                "outcome": "passed",
                "passed": True,
                "revalidation_required": False,
                "revalidation_reason": None,
            },
        ),
    )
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


def test_persist_helper_rejects_hash_mismatch_even_when_validated_flag_true(
    tmp_path: Path,
) -> None:
    from agents.aml_tools import _persist_react_investigation

    report = _valid_report()
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={"passed": True, "warnings": []},
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": "0" * 64,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    db_path = tmp_path / "direct.db"
    persisted, error = _persist_react_investigation(
        settings=_settings(sqlite_db_path=db_path),
        dataset_id=DatasetId.PAYSIM,
        record_id=RECORD,
        investigation_id="sar_react_paysim_test_" + "a" * 32,
        model_run_id="run_direct",
        react_result=react_result,
        validated=True,
        recommended_action="MONITOR",
        grounding_warnings=[],
        traces=[],
    )
    assert persisted is False
    assert error == "validation_binding_hash_mismatch"
    assert not db_path.exists()


def test_failed_validation_binding_is_not_persisted(monkeypatch: Any, tmp_path: Path) -> None:
    report = _valid_report()
    db_path = tmp_path / "failed_binding.db"
    aml_tools = _patch_react_wrapper(
        monkeypatch,
        react_result=_react_result(
            final_report=report,
            validated=False,
            final_status="validation_failed",
            validation_result={"passed": False, "warnings": ["bad"]},
            validation_binding={
                "source": "post_loop_validation",
                "report_hash": compute_report_hash(report),
                "dataset_id": "paysim",
                "record_id": RECORD,
                "outcome": "failed",
                "passed": False,
                "revalidation_required": True,
                "revalidation_reason": "no_matching_validation",
            },
        ),
    )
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
