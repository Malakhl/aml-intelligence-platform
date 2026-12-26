"""F5: a mid-investigation Groq -> Gemini switch must fail closed before HTTP I/O.

These tests verify Layer 1 (Gemini pre-flight thought_signature validation) and
Option A (FailoverLLMProvider blocks unsafe mid-investigation switches). They
never call a real provider.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import agents.sar_react_agent as sar_module
from agents.pattern_react_agent import run_pattern_react_agent
from agents.providers.base import (
    ConversationMessage,
    ToolDefinition,
)
from agents.providers.failover import FailoverLLMProvider
from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.providers.groq_adapter import GroqLLMProvider
from agents.react_runtime import ReActRuntime, ReActTool
from agents.sar_react_agent import run_sar_react_agent
from agents.verifier import compute_report_hash
from core.config import Settings
from core.exceptions import ProviderRequestError, ProviderUnavailableError
from domain.enums import DatasetId, GraphOntology
from graph.pattern_detector import PatternDetectionFinding, PatternDetectionReport, PatternType

RECORD = "ps_" + "a" * 64 + "_0000003_1234567890abcdef"
GROQ_SECRET = "gsk-unsigned-secret-never-leak"
GEMINI_SECRET = "gemini-unsigned-secret-never-leak"
THOUGHT_SIGNATURE_ERROR = "Function call is missing a thought_signature in functionCall parts."


def _settings(**overrides: Any) -> Settings:
    values = {"sar_agent_max_iterations": 6}
    values.update(overrides)
    return Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2], **values)


def _groq(handler: Any) -> GroqLLMProvider:
    return GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key=GROQ_SECRET,
        model="groq-test-model",
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )


def _gemini(handler: Any) -> GeminiLLMProvider:
    return GeminiLLMProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=GEMINI_SECRET,
        model="gemini-test-model",
        transport=httpx.MockTransport(handler),
    )


def _unsigned_tool_response(call_id: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": "get_case_subgraph",
                                    "arguments": json.dumps(
                                        {
                                            "dataset_id": "paysim",
                                            "record_id": RECORD,
                                            "hops": 1,
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


def _signature_rejection(_: httpx.Request) -> httpx.Response:
    return httpx.Response(400, json={"error": {"message": THOUGHT_SIGNATURE_ERROR}})


def _tool_definition() -> ToolDefinition:
    return ToolDefinition(
        name="get_case_subgraph",
        description="Retrieve a bounded synthetic case subgraph.",
        parameters={
            "type": "object",
            "properties": {
                "dataset_id": {"type": "string"},
                "record_id": {"type": "string"},
                "hops": {"type": "integer", "default": 2},
            },
            "required": ["dataset_id", "record_id"],
            "additionalProperties": False,
        },
    )


def _subgraph_payload() -> dict[str, Any]:
    return {
        "dataset_id": "paysim",
        "graph_ontology": "account_transfer_network",
        "focal_record_id": RECORD,
        "graph_source": "synthetic_test",
        "hop_depth": 1,
        "nodes": [{"id": "n1"}, {"id": "n2"}],
        "edges": [{"id": "e1"}],
    }


def _unsigned_history() -> list[ConversationMessage]:
    assistant = ConversationMessage.assistant(
        content=None,
        tool_calls=[
            {
                "id": "call_groq_unsigned_001",
                "type": "function",
                "function": {
                    "name": "get_case_subgraph",
                    "arguments": {"dataset_id": "paysim", "record_id": RECORD, "hops": 1},
                },
            }
        ],
    )
    return [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
        assistant,
        ConversationMessage.tool_result(
            "call_groq_unsigned_001",
            json.dumps(_subgraph_payload()),
        ),
    ]


def test_unsigned_groq_history_is_blocked_before_reaching_gemini() -> None:
    groq_calls = 0
    gemini_calls = 0
    executed: list[str] = []

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        if groq_calls == 1:
            return _unsigned_tool_response("call_groq_unsigned_001")
        return httpx.Response(429, text="rate limit mid-investigation")

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _signature_rejection(request)

    def executor(dataset_id: str, record_id: str, hops: int = 2) -> dict[str, Any]:
        executed.append(f"{dataset_id}:{record_id}")
        return _subgraph_payload()

    chain = FailoverLLMProvider(
        primary=_groq(groq_handler),
        secondary=_gemini(gemini_handler),
    )
    runtime = ReActRuntime(
        provider=chain,
        tools=[ReActTool(definition=_tool_definition(), executor=executor)],
        max_iterations=4,
    )
    result = runtime.run(system_prompt="System", user_message="User")

    assert result.status == "provider_error"
    assert "thought_signature" in str(result.error_message)
    assert "unsigned" in str(result.error_message).lower()
    assert result.final_answer is None
    assert [step.provider for step in result.steps] == ["groq"]
    assert groq_calls == 2
    assert gemini_calls == 0
    assert executed == [f"paysim:{RECORD}"]


def test_unsafe_switch_blocks_without_retry_or_gemini_request() -> None:
    groq_calls = 0
    gemini_calls = 0

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(429, text="rate limit")

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _signature_rejection(request)

    chain = FailoverLLMProvider(
        primary=_groq(groq_handler),
        secondary=_gemini(gemini_handler),
    )

    with pytest.raises(ProviderUnavailableError) as exc_info:
        chain.complete_with_tools(messages=_unsigned_history(), tools=[_tool_definition()])

    assert "thought_signature" in str(exc_info.value)
    assert GEMINI_SECRET not in str(exc_info.value)
    assert GROQ_SECRET not in str(exc_info.value)
    assert groq_calls == 1
    assert gemini_calls == 0
    assert chain._secondary_active is True
    assert chain._switch_blocked_by_history is True

    # Subsequent calls on the blocked chain must not retry Groq or forward to Gemini.
    with pytest.raises(ProviderUnavailableError):
        chain.complete_with_tools(messages=_unsigned_history(), tools=[_tool_definition()])
    assert groq_calls == 1
    assert gemini_calls == 0


@pytest.mark.parametrize(
    "bad_extra_content",
    [None, {}, {"google": {}}, {"google": {"thought_signature": ""}}, {"google": {"thought_signature": "   "}}, {"google": {"thought_signature": 123}}],
)
def test_gemini_preflight_rejects_unsigned_or_invalid_history_before_http(
    bad_extra_content: Any,
) -> None:
    gemini_calls = 0

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _signature_rejection(request)

    tool_call: dict[str, Any] = {
        "id": "call_groq_unsigned_001",
        "type": "function",
        "function": {
            "name": "get_case_subgraph",
            "arguments": {"dataset_id": "paysim", "record_id": RECORD, "hops": 1},
        },
    }
    if bad_extra_content is not None:
        tool_call["extra_content"] = bad_extra_content
    history = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
        ConversationMessage.assistant(content=None, tool_calls=[tool_call]),
        ConversationMessage.tool_result(
            "call_groq_unsigned_001",
            json.dumps(_subgraph_payload()),
        ),
    ]

    with pytest.raises(ProviderRequestError, match="thought_signature") as exc_info:
        _gemini(gemini_handler).complete_with_tools(
            messages=history,
            tools=[_tool_definition()],
        )

    assert gemini_calls == 0
    assert GEMINI_SECRET not in str(exc_info.value)


def test_sar_agent_fails_closed_to_deterministic_without_a_report(monkeypatch: Any) -> None:
    groq_calls = 0
    gemini_calls = 0
    retrieval_calls: list[str] = []

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        if groq_calls == 1:
            return _unsigned_tool_response("call_groq_unsigned_001")
        return httpx.Response(429, text="rate limit mid-investigation")

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _signature_rejection(request)

    def get_case_subgraph(
        dataset_id: str, record_id: str, hops: int = 2
    ) -> dict[str, Any]:
        retrieval_calls.append("get_case_subgraph")
        return _subgraph_payload()

    def unused(**_: Any) -> dict[str, Any]:
        raise AssertionError("unexpected tool call after unsafe switch")

    report = {"executive_summary": "synthetic fallback report"}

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

    def fake_validate(
        dataset_id: str, record_id: str, report_arg: Any, *, settings: Any = None
    ) -> dict[str, Any]:
        return {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report_arg),
            "passed": False,
            "warnings": ["synthetic deterministic validation failed"],
            "diagnostics": [],
            "verified_claim_ids": [],
            "grounding_passed": False,
        }

    monkeypatch.setattr(sar_module, "run_sar_investigation", fake_run)
    monkeypatch.setattr(sar_module, "validate_investigation_report", fake_validate)

    chain = FailoverLLMProvider(
        primary=_groq(groq_handler),
        secondary=_gemini(gemini_handler),
    )
    result = run_sar_react_agent(
        "paysim",
        RECORD,
        settings=_settings(),
        provider=chain,
        tool_executors={
            "get_case_subgraph": get_case_subgraph,
            "get_shap_explanation": unused,
            "detect_aml_patterns": unused,
            "validate_investigation_report": unused,
        },
    )

    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.requested_provider == "groq"
    assert result.validated is False
    assert result.final_report is None
    assert "thought_signature" in str(result.fallback_reason)
    assert groq_calls == 2
    assert gemini_calls == 0
    assert retrieval_calls == ["get_case_subgraph"]


def _pattern_payload() -> dict[str, Any]:
    finding = PatternDetectionFinding(
        case_id=RECORD,
        dataset_id=DatasetId.PAYSIM,
        graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
        pattern_type=PatternType.LAYERING,
        involved_nodes=["C100", "C200"],
        relevant_edges=["e1"],
        amounts={},
        metrics={"observed": 1},
        temporal_window="steps 1..2 (span=1)",
        detection_rule="deterministic_test_rule",
        evidence_details="Synthetic finding.",
        rule_strength=0.7,
        disclaimer="Deterministic graph patterns are investigative heuristics, not proof.",
    )
    counts = {p.value: (1 if p == PatternType.LAYERING else 0) for p in PatternType}
    return PatternDetectionReport(
        case_id=RECORD,
        dataset_id=DatasetId.PAYSIM,
        graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
        node_count_evaluated=2,
        edge_count_evaluated=1,
        patterns_detected=[finding],
        pattern_counts=counts,
        truncated_by_complexity_guard=False,
        disclaimer="Deterministic graph patterns are investigative heuristics, not proof.",
        complexity_notes="bounded test graph",
        limitations=["Deterministic heuristics are not proof of money laundering."],
    ).model_dump(mode="json")


def test_pattern_agent_fails_closed_without_calling_gemini() -> None:
    groq_calls = 0
    gemini_calls = 0
    tool_calls: list[str] = []

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        if groq_calls == 1:
            return _unsigned_tool_response("call_groq_pattern_001")
        return httpx.Response(429, text="rate limit mid-investigation")

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _signature_rejection(request)

    def get_case_subgraph(dataset_id: str, record_id: str, hops: int = 2) -> dict[str, Any]:
        tool_calls.append("get_case_subgraph")
        return _subgraph_payload()

    def detect_aml_patterns(dataset_id: str, record_id: str) -> dict[str, Any]:
        tool_calls.append("detect_aml_patterns")
        return _pattern_payload()

    def get_typology_rules(dataset_id: str | None = None) -> dict[str, Any]:
        tool_calls.append("get_typology_rules")
        return {
            "dataset_filter": dataset_id or "paysim",
            "typologies": {},
            "disposition_policy": {},
            "pattern_disclaimer": "heuristics only",
        }

    chain = FailoverLLMProvider(
        primary=_groq(groq_handler),
        secondary=_gemini(gemini_handler),
    )
    result = run_pattern_react_agent(
        "paysim",
        RECORD,
        settings=_settings(pattern_agent_max_iterations=5, pattern_agent_deterministic_fallback=True),
        provider=chain,
        tool_executors={
            "get_case_subgraph": get_case_subgraph,
            "detect_aml_patterns": detect_aml_patterns,
            "get_typology_rules": get_typology_rules,
        },
    )

    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.requested_provider == "groq"
    assert result.analyst_interpretation is None
    assert result.execution_trace == []
    assert [f.pattern_type.value for f in result.detected_patterns] == ["LAYERING"]
    assert "thought_signature" in str(result.fallback_reason)
    assert groq_calls == 2
    assert gemini_calls == 0
    assert tool_calls == ["get_case_subgraph", "detect_aml_patterns", "get_typology_rules"]


def test_sar_final_answer_rejection_then_groq_429_does_not_call_gemini(
    monkeypatch: Any,
) -> None:
    groq_calls = 0
    gemini_calls = 0

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        if groq_calls == 1:
            return _unsigned_tool_response("call_groq_unsigned_001")
        if groq_calls == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "not valid json report"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                },
            )
        return httpx.Response(429, text="rate limit after rejected answer")

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _signature_rejection(request)

    def unused(**_: Any) -> dict[str, Any]:
        raise AssertionError("unexpected tool call")

    monkeypatch.setattr(
        sar_module,
        "run_sar_investigation",
        lambda *args, **kwargs: {"final_report": {"executive_summary": "synthetic"}},
    )
    monkeypatch.setattr(
        sar_module,
        "validate_investigation_report",
        lambda dataset_id, record_id, report_arg, **kwargs: {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report_arg),
            "passed": False,
            "warnings": ["synthetic failure"],
            "diagnostics": [],
            "verified_claim_ids": [],
            "grounding_passed": False,
        },
    )

    chain = FailoverLLMProvider(
        primary=_groq(groq_handler),
        secondary=_gemini(gemini_handler),
    )
    result = run_sar_react_agent(
        "paysim",
        RECORD,
        settings=_settings(),
        provider=chain,
        tool_executors={
            "get_case_subgraph": lambda dataset_id, record_id, hops=2: _subgraph_payload(),
            "get_shap_explanation": unused,
            "detect_aml_patterns": unused,
            "validate_investigation_report": unused,
        },
    )

    assert result.final_status == "deterministic_fallback"
    assert result.validated is False
    assert result.final_report is None
    assert groq_calls == 3
    assert gemini_calls == 0
