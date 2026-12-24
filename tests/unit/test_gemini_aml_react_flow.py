"""Mocked Gemini + failover tests against the real SAR and Pattern AML ReAct agents.

Every provider uses `httpx.MockTransport`. Tool executors are synthetic. No API
key, database, neo4j connection, or real AML artifact is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
import pytest

import agents.sar_react_agent as sar_module
from agents.aml_tools import _unverified_persistence_reason
from agents.pattern_react_agent import PatternAnalysisResult, run_pattern_react_agent
from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    ToolChoice,
)
from agents.providers.failover import FailoverLLMProvider
from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.sar_react_agent import SarReActResult, run_sar_react_agent
from agents.state import (
    EvidenceReference,
    GroundedClaim,
    InvestigationReport,
    RecommendedStepItem,
    SentenceClaimBinding,
    StructuredProposition,
    TypologyMappingItem,
)
from agents.verifier import compute_report_hash
from core.config import Settings
from core.exceptions import ProviderConfigError, ProviderRateLimitError
from domain.enums import DatasetId, GraphOntology
from graph.pattern_detector import PatternDetectionFinding, PatternDetectionReport, PatternType

RECORD = "ps_" + "a" * 64 + "_0000003_1234567890abcdef"
OTHER_RECORD = "ps_" + "b" * 64 + "_0000004_abcdef0123456789"
GROQ_SECRET = "gsk-flow-secret-never-leak"
GEMINI_SECRET = "gemini-flow-secret-never-leak"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "sar_agent_max_iterations": 8,
        "sar_agent_max_retrieval_calls": 4,
        "sar_agent_max_validation_attempts": 3,
        "sar_agent_max_revisions": 2,
        "pattern_agent_max_iterations": 5,
        "pattern_agent_deterministic_fallback": True,
    }
    values.update(overrides)
    return Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2], **values)


def _gemini(handler: Any) -> GeminiLLMProvider:
    return GeminiLLMProvider(
        base_url=GEMINI_BASE_URL,
        api_key=GEMINI_SECRET,
        model="gemini-test-model",
        transport=httpx.MockTransport(handler),
    )


class _RateLimitedGroq(BaseLLMProvider):
    """Fake primary that always signals HTTP 429 (quota/rate limit)."""

    provider_name = "groq"
    model = "groq-test-model"
    supports_tool_calling = True

    def __init__(self) -> None:
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def complete_structured(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ReAct agents must use complete_with_tools")

    def complete_with_tools(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise ProviderRateLimitError("simulated Groq HTTP 429")


def _response(
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    content: str | None = None,
    finish_reason: str = "tool_calls",
) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        },
    )


def _raw_call(
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    signature: str | None = None,
) -> dict[str, Any]:
    call: dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    if signature is not None:
        call["extra_content"] = {"google": {"thought_signature": signature}}
    return call


def _signature(signature: str) -> dict[str, Any]:
    return {"google": {"thought_signature": signature}}


# --------------------------------------------------------------------------- SAR


def _valid_report() -> dict[str, Any]:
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


class _SarRecorder:
    def __init__(self, *, forge: str | None = None) -> None:
        self.forge = forge
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.validate_calls = 0

    def get_case_subgraph(self, dataset_id: str, record_id: str, hops: int = 2) -> dict[str, Any]:
        self.calls.append(("get_case_subgraph", {"dataset_id": dataset_id, "record_id": record_id}))
        return {
            "dataset_id": dataset_id,
            "graph_ontology": "account_transfer_network",
            "focal_record_id": record_id,
            "graph_source": "synthetic_test",
            "hop_depth": hops,
            "nodes": [{"id": "n1"}, {"id": "n2"}],
            "edges": [{"id": "e1"}],
        }

    def get_shap_explanation(self, dataset_id: str, record_id: str) -> dict[str, Any]:
        self.calls.append(("get_shap_explanation", {"dataset_id": dataset_id, "record_id": record_id}))
        return {"dataset_id": dataset_id, "record_id": record_id, "risk_score": 90.0, "top_attributions": []}

    def detect_aml_patterns(self, dataset_id: str, record_id: str) -> dict[str, Any]:
        self.calls.append(("detect_aml_patterns", {"dataset_id": dataset_id, "record_id": record_id}))
        return {"dataset_id": dataset_id, "pattern_counts": {"LAYERING": 1}, "patterns_detected": []}

    def validate_investigation_report(
        self, dataset_id: str, record_id: str, report: Any
    ) -> dict[str, Any]:
        self.calls.append(("validate_investigation_report", {"dataset_id": dataset_id}))
        self.validate_calls += 1
        result = {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report),
            "passed": True,
            "warnings": [],
            "diagnostics": [],
            "verified_claim_ids": ["c_risk"],
            "grounding_passed": True,
        }
        if self.forge == "hash":
            result["report_hash"] = "0" * 64
        elif self.forge == "dataset":
            result["dataset_id"] = "elliptic"
        elif self.forge == "record":
            result["record_id"] = OTHER_RECORD
        return result

    def executors(self) -> dict[str, Callable[..., Any]]:
        return {
            "get_case_subgraph": self.get_case_subgraph,
            "get_shap_explanation": self.get_shap_explanation,
            "detect_aml_patterns": self.detect_aml_patterns,
            "validate_investigation_report": self.validate_investigation_report,
        }


def _run_sar(
    handler: Any,
    recorder: _SarRecorder,
) -> tuple[SarReActResult, int]:
    primary = _RateLimitedGroq()
    chain = FailoverLLMProvider(primary=primary, secondary=_gemini(handler))
    result = run_sar_react_agent(
        "paysim",
        RECORD,
        settings=_settings(),
        provider=chain,
        tool_executors=recorder.executors(),
    )
    return result, primary.calls


def test_sar_agent_completes_on_gemini_after_groq_429() -> None:
    report = _valid_report()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        turn = len(requests)
        if turn == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_sar_subgraph_001",
                        "get_case_subgraph",
                        {"dataset_id": "paysim", "record_id": RECORD, "hops": 2},
                        "sig-sar-subgraph",
                    )
                ]
            )
        if turn == 2:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_sar_validate_001",
                        "validate_investigation_report",
                        {"dataset_id": "paysim", "record_id": RECORD, "report": report},
                        "sig-sar-validate",
                    )
                ]
            )
        return _response(content=json.dumps(report), finish_reason="stop")

    recorder = _SarRecorder()
    result, groq_calls = _run_sar(handler, recorder)

    assert result.final_status == "completed"
    assert result.validated is True
    assert result.final_report == report
    assert result.provider == "gemini"
    assert result.requested_provider == "groq"
    assert result.actual_provider == "gemini"
    assert result.deterministic_fallback_used is False
    assert result.validation_binding is not None
    assert result.validation_binding["source"] == "llm_tool"
    assert result.validation_binding["report_hash"] == compute_report_hash(report)
    assert groq_calls == 1
    assert recorder.validate_calls == 1
    assert len(requests) == 3
    assert requests[1]["messages"][2]["tool_calls"][0]["extra_content"] == _signature(
        "sig-sar-subgraph"
    )
    assert requests[2]["messages"][4]["tool_calls"][0]["extra_content"] == _signature(
        "sig-sar-validate"
    )
    for body in requests:
        assert "skip_thought_signature_validator" not in json.dumps(body)


# ----------------------------------------------------------------------- Pattern


def _finding(dataset_id: str, record_id: str, pattern: str = "LAYERING") -> PatternDetectionFinding:
    ontology = (
        GraphOntology.ACCOUNT_TRANSFER_NETWORK
        if dataset_id == "paysim"
        else GraphOntology.TRANSACTION_DEPENDENCY_GRAPH
    )
    nodes = ["C100", "C200"] if dataset_id == "paysim" else ["tx_1", "tx_2"]
    edges = ["e1", "e2"] if dataset_id == "paysim" else ["tx_1->tx_2"]
    return PatternDetectionFinding(
        case_id=record_id,
        dataset_id=DatasetId(dataset_id),
        graph_ontology=ontology,
        pattern_type=PatternType(pattern),
        involved_nodes=nodes,
        relevant_edges=edges,
        amounts={},
        metrics={"observed": 2},
        temporal_window="steps 1..2 (span=1)",
        detection_rule="deterministic_test_rule",
        evidence_details="Deterministic test finding.",
        rule_strength=0.7,
        disclaimer="Deterministic graph patterns are investigative heuristics, not proof.",
    )


def _pattern_payload(dataset_id: str = "paysim", record_id: str = RECORD) -> dict[str, Any]:
    findings = [_finding(dataset_id, record_id)]
    counts = {
        pattern.value: sum(1 for finding in findings if finding.pattern_type == pattern)
        for pattern in PatternType
    }
    report = PatternDetectionReport(
        case_id=record_id,
        dataset_id=DatasetId(dataset_id),
        graph_ontology=(
            GraphOntology.ACCOUNT_TRANSFER_NETWORK
            if dataset_id == "paysim"
            else GraphOntology.TRANSACTION_DEPENDENCY_GRAPH
        ),
        node_count_evaluated=2,
        edge_count_evaluated=2,
        patterns_detected=findings,
        pattern_counts=counts,
        truncated_by_complexity_guard=False,
        disclaimer="Deterministic graph patterns are investigative heuristics, not proof.",
        complexity_notes="bounded test graph",
        limitations=["Deterministic heuristics are not proof of money laundering."],
    )
    return report.model_dump(mode="json")


def _subgraph_payload(dataset_id: str = "paysim", record_id: str = RECORD) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "graph_ontology": (
            "account_transfer_network" if dataset_id == "paysim" else "transaction_dependency_graph"
        ),
        "focal_record_id": record_id,
        "graph_source": "synthetic_test",
        "hop_depth": 2,
        "nodes": [{"id": "n1"}, {"id": "n2"}],
        "edges": [{"id": "e1"}],
        "networkx_metrics": {"density": 0.5},
    }


def _typology_payload(dataset_id: str = "paysim") -> dict[str, Any]:
    return {
        "dataset_filter": dataset_id,
        "typologies": {"PAYSIM_RAPID_PASSTHROUGH_LAYERING": {"dataset_id": "paysim"}},
        "disposition_policy": {},
        "pattern_disclaimer": "heuristics only",
    }


class _PatternRecorder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_case_subgraph(self, dataset_id: str, record_id: str, hops: int = 2) -> dict[str, Any]:
        self.calls.append("get_case_subgraph")
        return _subgraph_payload(dataset_id, record_id)

    def detect_aml_patterns(self, dataset_id: str, record_id: str) -> dict[str, Any]:
        self.calls.append("detect_aml_patterns")
        return _pattern_payload(dataset_id, record_id)

    def get_typology_rules(self, dataset_id: str | None = None) -> dict[str, Any]:
        self.calls.append("get_typology_rules")
        return _typology_payload(dataset_id or "paysim")

    def executors(self) -> dict[str, Callable[..., Any]]:
        return {
            "get_case_subgraph": self.get_case_subgraph,
            "detect_aml_patterns": self.detect_aml_patterns,
            "get_typology_rules": self.get_typology_rules,
        }


def _run_pattern(
    handler: Any,
    recorder: _PatternRecorder | None = None,
) -> tuple[PatternAnalysisResult, _PatternRecorder, int]:
    rec = recorder or _PatternRecorder()
    primary = _RateLimitedGroq()
    chain = FailoverLLMProvider(primary=primary, secondary=_gemini(handler))
    result = run_pattern_react_agent(
        "paysim",
        RECORD,
        settings=_settings(),
        provider=chain,
        tool_executors=rec.executors(),
    )
    return result, rec, primary.calls


def test_pattern_agent_grounds_gemini_output_in_detector_findings() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        turn = handler.calls
        handler.calls += 1
        if turn == 0:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_pattern_detect_001",
                        "detect_aml_patterns",
                        {"dataset_id": "paysim", "record_id": RECORD},
                        "sig-pattern-detect",
                    )
                ]
            )
        return _response(
            content=json.dumps(
                {
                    "detected_patterns": ["LAYERING", "MONEY_MULE_RING"],
                    "summary": "Layering seen; a mule ring was claimed.",
                }
            ),
            finish_reason="stop",
        )

    handler.calls = 0
    result, rec, groq_calls = _run_pattern(handler)

    assert result.final_status == "completed"
    assert result.provider == "gemini"
    assert result.requested_provider == "groq"
    assert result.deterministic_fallback_used is False
    assert [finding.pattern_type.value for finding in result.detected_patterns] == ["LAYERING"]
    assert "MONEY_MULE_RING" in result.llm_declared_pattern_types
    assert any("MONEY_MULE_RING" in item for item in result.investigation_limitations)
    # The summary mentions a pattern that the detector did not find, so it is not kept.
    assert result.analyst_interpretation is None
    assert groq_calls == 1
    assert rec.calls.count("detect_aml_patterns") >= 1


def test_two_parallel_gemini_calls_preserve_ids_order_signatures_and_results() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_parallel_alpha_001",
                        "get_case_subgraph",
                        {"dataset_id": "paysim", "record_id": RECORD, "hops": 2},
                        "sig-parallel-alpha",
                    ),
                    _raw_call(
                        "call_parallel_beta_002",
                        "get_typology_rules",
                        {"dataset_id": "paysim"},
                        "sig-parallel-beta",
                    ),
                ]
            )
        return _response(
            content=json.dumps({"detected_patterns": ["LAYERING"], "summary": "Grounded."}),
            finish_reason="stop",
        )

    result, _, _ = _run_pattern(handler)

    first_turn = result.execution_trace[0]["tool_calls"]
    assert [observation["tool_call_id"] for observation in first_turn] == [
        "call_parallel_alpha_001",
        "call_parallel_beta_002",
    ]
    assert [observation["tool_name"] for observation in first_turn] == [
        "get_case_subgraph",
        "get_typology_rules",
    ]

    replayed = requests[1]["messages"]
    assert [message["role"] for message in replayed] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    sent_calls = replayed[2]["tool_calls"]
    assert [call["id"] for call in sent_calls] == [
        "call_parallel_alpha_001",
        "call_parallel_beta_002",
    ]
    assert [call["extra_content"] for call in sent_calls] == [
        _signature("sig-parallel-alpha"),
        _signature("sig-parallel-beta"),
    ]
    assert [message["tool_call_id"] for message in replayed[3:]] == [
        "call_parallel_alpha_001",
        "call_parallel_beta_002",
    ]
    assert json.loads(replayed[3]["content"])["graph_ontology"] == "account_transfer_network"
    assert json.loads(replayed[4]["content"])["dataset_filter"] == "paysim"
    assert "skip_thought_signature_validator" not in json.dumps(requests[1])


def test_sar_observation_compaction_preserves_tool_call_signatures() -> None:
    report = _valid_report()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        turn = len(requests)
        if turn == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_compact_subgraph_001",
                        "get_case_subgraph",
                        {"dataset_id": "paysim", "record_id": RECORD, "hops": 2},
                        "sig-compact-subgraph",
                    )
                ]
            )
        if turn == 2:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_compact_shap_002",
                        "get_shap_explanation",
                        {"dataset_id": "paysim", "record_id": RECORD},
                        "sig-compact-shap",
                    )
                ]
            )
        if turn == 3:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_compact_validate_003",
                        "validate_investigation_report",
                        {"dataset_id": "paysim", "record_id": RECORD, "report": report},
                        "sig-compact-validate",
                    )
                ]
            )
        return _response(content=json.dumps(report), finish_reason="stop")

    result, _ = _run_sar(handler, _SarRecorder())

    assert result.final_status == "completed"
    assert len(requests) == 4
    third = requests[2]["messages"]
    assert third[3]["content"] == "<compacted previous observation>"
    assert third[2]["tool_calls"][0]["extra_content"] == _signature("sig-compact-subgraph")
    assert third[4]["tool_calls"][0]["extra_content"] == _signature("sig-compact-shap")
    assert third[3]["tool_call_id"] == "call_compact_subgraph_001"


def test_malformed_gemini_arguments_fall_back_without_reusing_the_llm_report(
    monkeypatch: Any,
) -> None:
    report = _valid_report()
    calls = {"gemini": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        calls["gemini"] += 1
        return _response(
            tool_calls=[
                {
                    "id": "call_bad_json_001",
                    "type": "function",
                    "function": {"name": "get_case_subgraph", "arguments": "{not-json"},
                }
            ]
        )

    def fake_run(
        dataset_id: str, record_id: str, *, mode: str, settings: Any, persist: bool = True
    ) -> dict[str, Any]:
        assert persist is False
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
            "verified_claim_ids": ["c_risk"],
            "grounding_passed": True,
        }

    monkeypatch.setattr(sar_module, "run_sar_investigation", fake_run)
    monkeypatch.setattr(sar_module, "validate_investigation_report", fake_validate)

    result, groq_calls = _run_sar(handler, _SarRecorder())

    assert calls["gemini"] == 1
    assert groq_calls == 1
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.requested_provider == "groq"
    assert result.final_status != "completed"
    assert "gemini fallback failed (ProviderUnavailableError)" in str(result.fallback_reason)


def test_empty_gemini_response_uses_deterministic_pattern_fallback() -> None:
    calls = {"gemini": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        calls["gemini"] += 1
        return _response(content=None, tool_calls=None, finish_reason="stop")

    recorder = _PatternRecorder()
    result, rec, groq_calls = _run_pattern(handler, recorder)

    assert calls["gemini"] == 1
    assert groq_calls == 1
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.requested_provider == "groq"
    assert result.analyst_interpretation is None
    assert result.execution_trace == []
    assert rec.calls == ["detect_aml_patterns", "get_typology_rules"]
    assert "gemini fallback failed (ProviderUnavailableError)" in str(result.fallback_reason)


def test_sar_iteration_limit_returns_no_report_and_no_validation() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        call_id = f"call_limit_{len(requests):03d}_x"
        return _response(
            tool_calls=[
                _raw_call(
                    call_id,
                    "get_case_subgraph",
                    {"dataset_id": "paysim", "record_id": RECORD, "hops": 1},
                    f"sig-limit-{len(requests)}",
                )
            ]
        )

    primary = _RateLimitedGroq()
    chain = FailoverLLMProvider(primary=primary, secondary=_gemini(handler))
    recorder = _SarRecorder()
    result = run_sar_react_agent(
        "paysim",
        RECORD,
        settings=_settings(),
        provider=chain,
        tool_executors=recorder.executors(),
        max_iterations=2,
    )

    assert result.final_status == "max_iterations"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_result is None
    assert result.validation_binding is not None
    assert result.validation_binding["outcome"] == "not_validated"
    assert recorder.validate_calls == 0
    assert len(requests) == 2


@pytest.mark.parametrize("forge", ["hash", "dataset", "record"])
def test_forged_validation_observation_is_rejected_by_system_gate(forge: str) -> None:
    report = _valid_report()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_forged_validate_001",
                        "validate_investigation_report",
                        {"dataset_id": "paysim", "record_id": RECORD, "report": report},
                        "sig-forged-validate",
                    )
                ]
            )
        return _response(content=json.dumps(report), finish_reason="stop")

    recorder = _SarRecorder(forge=forge)
    result, _ = _run_sar(handler, recorder)

    assert result.final_status == "validation_failed"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_result is not None
    assert result.validation_result["passed"] is False
    assert "mismatch" in " ".join(result.validation_result["warnings"]).lower()
    llm_observation = result.execution_trace[0]["tool_calls"][0]["observation"]
    assert llm_observation["passed"] is False
    assert llm_observation["validation_binding_verified"] is False
    assert result.validation_binding is not None
    assert result.validation_binding["outcome"] == "failed"


def test_persistence_gate_denies_unverified_bindings() -> None:
    report = {"executive_summary": "synthetic report"}
    report_hash = compute_report_hash(report)

    def result_with(binding: dict[str, Any], validation: Any) -> SarReActResult:
        return SarReActResult(
            record_id=RECORD,
            dataset_id="paysim",
            final_report=report,
            validation_result=validation,
            final_status="completed",
            execution_trace=[],
            decision_summary="synthetic",
            provider="gemini",
            requested_provider="groq",
            model="gemini-test-model",
            latency_ms=1.0,
            iterations=1,
            validated=True,
            validation_binding=binding,
        )

    base_binding = {
        "source": "post_loop_validation",
        "report_hash": report_hash,
        "dataset_id": "paysim",
        "record_id": RECORD,
        "outcome": "passed",
        "passed": True,
        "revalidation_required": False,
        "revalidation_reason": None,
    }

    assert _unverified_persistence_reason(result_with(base_binding, None), validated=True) == (
        "validation_result_not_bound"
    )

    wrong_hash = dict(base_binding, report_hash="0" * 64)
    assert _unverified_persistence_reason(result_with(wrong_hash, None), validated=True) == (
        "validation_binding_hash_mismatch"
    )

    wrong_record = dict(base_binding, record_id=OTHER_RECORD)
    assert _unverified_persistence_reason(result_with(wrong_record, None), validated=True) == (
        "validation_binding_record_mismatch"
    )


def test_gemini_secrets_and_signatures_do_not_leak_into_results() -> None:
    report = _valid_report()

    def handler(_: httpx.Request) -> httpx.Response:
        return _response(content=json.dumps(report), finish_reason="stop")

    result, _ = _run_sar(handler, _SarRecorder())
    serialized = result.model_dump(mode="json")
    text = json.dumps(serialized)
    assert GEMINI_SECRET not in text
    assert GROQ_SECRET not in text
    assert result.provider == "gemini"
