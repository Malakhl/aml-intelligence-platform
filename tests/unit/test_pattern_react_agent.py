"""Phase C1 tests for the ReAct Pattern Detector Agent.

All providers here are fake or use httpx.MockTransport. No API key is needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
import pytest

from agents.pattern_react_agent import (
    PATTERN_AGENT_TOOL_NAMES,
    PatternAnalysisResult,
    run_pattern_react_agent,
)
from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    LLMCompletionMetadata,
    ToolCall,
    ToolCallFunction,
    ToolChoice,
    ToolCompletionResult,
)
from agents.providers.groq_adapter import GroqLLMProvider
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.enums import DatasetId, GraphOntology
from graph.pattern_detector import PatternDetectionFinding, PatternDetectionReport, PatternType

RECORD = "ps_" + "a" * 64 + "_0000003_1234567890abcdef"
SECRET = "gsk-react-secret-never-leak"


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "pattern_agent_mode": "deterministic",
        "pattern_agent_max_iterations": 4,
        "pattern_agent_deterministic_fallback": True,
    }
    values.update(overrides)
    return Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2], **values)


def _metadata(**overrides: Any) -> LLMCompletionMetadata:
    values = {
        "provider": "fake_react",
        "model": "fake-react-model",
        "prompt_tokens": 12,
        "completion_tokens": 6,
        "latency_ms": 1.5,
        "finish_reason": "tool_calls",
    }
    values.update(overrides)
    return LLMCompletionMetadata(**values)


def _tool_result(
    calls: Sequence[tuple[str, dict[str, Any]]],
    *,
    prefix: str = "call",
) -> ToolCompletionResult:
    return ToolCompletionResult(
        content=None,
        tool_calls=[
            ToolCall(
                id=f"{prefix}_{index}",
                function=ToolCallFunction(name=name, arguments=arguments),
            )
            for index, (name, arguments) in enumerate(calls)
        ],
        metadata=_metadata(),
    )


def _final_result(content: str) -> ToolCompletionResult:
    return ToolCompletionResult(
        content=content,
        tool_calls=[],
        metadata=_metadata(model="fake-react-model", finish_reason="stop"),
    )


class _ScriptedProvider(BaseLLMProvider):
    """Fake provider returning a fixed script of tool-calling responses."""

    provider_name = "fake_react"
    supports_tool_calling = True
    model = "fake-react-model"

    def __init__(
        self,
        script: Sequence[ToolCompletionResult | Exception | Callable[[Any], ToolCompletionResult]],
        *,
        available: bool = True,
    ) -> None:
        self.script = list(script)
        self.available = available
        self.calls: list[list[ConversationMessage]] = []

    def is_available(self) -> bool:
        return self.available

    def complete_structured(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Pattern ReAct agent must use complete_with_tools")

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


def _pattern_payload(
    dataset_id: str = "paysim",
    record_id: str = RECORD,
    patterns: Sequence[str] = ("LAYERING",),
) -> dict[str, Any]:
    findings = [_finding(dataset_id, record_id, pattern) for pattern in patterns]
    counts = {pattern.value: sum(1 for f in findings if f.pattern_type == pattern) for pattern in PatternType}
    ontology = (
        GraphOntology.ACCOUNT_TRANSFER_NETWORK
        if dataset_id == "paysim"
        else GraphOntology.TRANSACTION_DEPENDENCY_GRAPH
    )
    report = PatternDetectionReport(
        case_id=record_id,
        dataset_id=DatasetId(dataset_id),
        graph_ontology=ontology,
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
    ontology = (
        "account_transfer_network" if dataset_id == "paysim" else "transaction_dependency_graph"
    )
    return {
        "dataset_id": dataset_id,
        "graph_ontology": ontology,
        "focal_record_id": record_id,
        "graph_source": "test",
        "hop_depth": 2,
        "nodes": [{"id": "n1"}, {"id": "n2"}],
        "edges": [{"id": "e1"}],
        "networkx_metrics": {"density": 0.5},
    }


def _typology_payload(dataset_id: str = "paysim") -> dict[str, Any]:
    return {
        "dataset_filter": dataset_id,
        "typologies": {
            "PAYSIM_RAPID_PASSTHROUGH_LAYERING": {"dataset_id": "paysim"},
            "ELLIPTIC_UTXO_PEELING_CHAIN": {"dataset_id": "elliptic"},
        },
        "disposition_policy": {},
        "pattern_disclaimer": "heuristics only",
    }


class _Recorder:
    def __init__(self, dataset_id: str = "paysim", record_id: str = RECORD) -> None:
        self.dataset_id = dataset_id
        self.record_id = record_id
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail_subgraph = False
        self.fail_detect = False

    def get_case_subgraph(self, dataset_id: str, record_id: str, hops: int = 2) -> dict[str, Any]:
        self.calls.append(("get_case_subgraph", {"dataset_id": dataset_id, "record_id": record_id, "hops": hops}))
        if self.fail_subgraph:
            raise RuntimeError("subgraph backend unavailable")
        return _subgraph_payload(dataset_id, record_id)

    def detect_aml_patterns(self, dataset_id: str, record_id: str) -> dict[str, Any]:
        self.calls.append(("detect_aml_patterns", {"dataset_id": dataset_id, "record_id": record_id}))
        if self.fail_detect:
            raise RuntimeError("detector backend unavailable")
        return _pattern_payload(dataset_id, record_id)

    def get_typology_rules(self, dataset_id: str | None = None) -> dict[str, Any]:
        self.calls.append(("get_typology_rules", {"dataset_id": dataset_id}))
        return _typology_payload(dataset_id or self.dataset_id)

    def executors(self) -> dict[str, Callable[..., Any]]:
        return {
            "get_case_subgraph": self.get_case_subgraph,
            "detect_aml_patterns": self.detect_aml_patterns,
            "get_typology_rules": self.get_typology_rules,
        }

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


def _run(
    script: Sequence[Any],
    *,
    dataset_id: str = "paysim",
    record_id: str = RECORD,
    recorder: _Recorder | None = None,
    available: bool = True,
    **kwargs: Any,
) -> tuple[PatternAnalysisResult, _Recorder, _ScriptedProvider]:
    rec = recorder or _Recorder(dataset_id, record_id)
    provider = _ScriptedProvider(script, available=available)
    result = run_pattern_react_agent(
        dataset_id,
        record_id,
        settings=_settings(),
        provider=provider,
        tool_executors=rec.executors(),
        **kwargs,
    )
    return result, rec, provider


def test_single_tool_call_then_final_answer() -> None:
    result, rec, provider = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD, "hops": 2})]),
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Layering seen."})),
        ]
    )
    assert result.final_status == "completed"
    assert result.deterministic_fallback_used is False
    assert len(result.execution_trace) == 2
    assert len(provider.calls) == 2
    assert provider.calls[1][-1].role == "tool"
    assert result.graph_observations["node_count"] == 2
    assert result.graph_observations["edge_count"] == 1
    assert [f.pattern_type.value for f in result.detected_patterns] == ["LAYERING"]
    assert result.evidence_references[0].source == "deterministic_pattern_detector"
    assert result.prompt_tokens == 24
    assert result.iterations == 2
    assert "detect_aml_patterns" in rec.names()  # grounding verification


def test_multiple_sequential_tool_calls() -> None:
    result, _, provider = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})], prefix="a"),
            _tool_result([("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD})], prefix="b"),
            _tool_result([("get_typology_rules", {"dataset_id": "paysim"})], prefix="c"),
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Done."})),
        ]
    )
    assert result.final_status == "completed"
    assert len(result.execution_trace) == 4
    assert len(provider.calls) == 4
    assert result.relevant_typology_rules == ["PAYSIM_RAPID_PASSTHROUGH_LAYERING"]
    # Every later provider turn must include the earlier tool observations.
    assert any(message.role == "tool" for message in provider.calls[1])
    assert any(message.role == "tool" for message in provider.calls[2])
    assert any(message.role == "tool" for message in provider.calls[3])


def test_tool_selection_depends_on_previous_observation() -> None:
    def choose_from_observation(messages: Sequence[ConversationMessage]) -> ToolCompletionResult:
        tool_messages = [message for message in messages if message.role == "tool"]
        assert tool_messages, "second turn must see the first observation"
        payload = json.loads(tool_messages[-1].content or "{}")
        assert len(payload.get("nodes") or []) == 2
        return _tool_result(
            [("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD})],
            prefix="chosen",
        )

    result, _, provider = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})], prefix="first"),
            choose_from_observation,
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Grounded."})),
        ]
    )
    assert result.final_status == "completed"
    assert [step["tool_calls"][0]["tool_name"] for step in result.execution_trace[:2]] == [
        "get_case_subgraph",
        "detect_aml_patterns",
    ]
    assert len(provider.calls) == 3


def test_multiple_tool_calls_in_one_response() -> None:
    result, rec, _ = _run(
        [
            _tool_result(
                [
                    ("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD}),
                    ("get_typology_rules", {"dataset_id": "paysim"}),
                ]
            ),
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Both used."})),
        ]
    )
    assert result.final_status == "completed"
    assert [obs["tool_name"] for obs in result.execution_trace[0]["tool_calls"]] == [
        "get_case_subgraph",
        "get_typology_rules",
    ]
    assert rec.names().count("get_case_subgraph") == 1
    assert rec.names().count("get_typology_rules") == 1


def test_invalid_tool_name_is_rejected_without_execution() -> None:
    result, rec, _ = _run(
        [
            _tool_result([("run_shell", {"command": "rm -rf /"})]),
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Recovered."})),
        ]
    )
    first = result.execution_trace[0]["tool_calls"][0]
    assert first["status"] == "error"
    assert "not allowlisted" in first["error"]
    assert "run_shell" not in rec.names()
    assert result.final_status == "completed"


def test_invalid_tool_arguments_are_rejected_before_execution() -> None:
    result, rec, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim"})]),
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Recovered."})),
        ]
    )
    first = result.execution_trace[0]["tool_calls"][0]
    assert first["status"] == "error"
    assert "record_id" in first["error"]
    assert "get_case_subgraph" not in rec.names()
    assert result.final_status == "completed"


def test_malformed_provider_response_uses_fallback() -> None:
    result, rec, _ = _run([ProviderConfigError("malformed response envelope")])
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.execution_trace == []
    assert result.iterations == 0
    assert "Deterministic fallback used" in result.investigation_limitations[-2]
    assert len(result.detected_patterns) == 1
    assert "detect_aml_patterns" in rec.names()


def test_tool_execution_error_is_observed_and_loop_continues() -> None:
    rec = _Recorder()
    rec.fail_subgraph = True
    result, _, _ = _run(
        [
            _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Detector only."})),
        ],
        recorder=rec,
    )
    first = result.execution_trace[0]["tool_calls"][0]
    assert first["status"] == "error"
    assert "subgraph backend unavailable" in first["error"]
    assert result.final_status == "completed"
    assert result.graph_observations == {}


def test_maximum_iteration_limit_stops_the_loop() -> None:
    loop = _tool_result([("get_case_subgraph", {"dataset_id": "paysim", "record_id": RECORD})])
    result, _, provider = _run([loop], max_iterations=2)
    assert result.final_status == "max_iterations"
    assert result.deterministic_fallback_used is False
    assert len(result.execution_trace) == 2
    assert len(provider.calls) == 2
    assert any("maximum iteration limit" in item for item in result.investigation_limitations)


def test_unavailable_provider_uses_deterministic_fallback() -> None:
    result, rec, provider = _run(
        [_final_result("{}")],
        available=False,
    )
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert provider.calls == []
    assert "get_case_subgraph" not in rec.names()
    assert "detect_aml_patterns" in rec.names()


def test_fallback_metadata_keeps_requested_groq_model_separate() -> None:
    rec = _Recorder()
    provider = _ScriptedProvider([_final_result("{}")], available=False)
    provider.provider_name = "groq"
    provider.model = "openai/gpt-oss-120b"
    result = run_pattern_react_agent(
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


def test_deterministic_fallback_can_be_disabled() -> None:
    rec = _Recorder()
    provider = _ScriptedProvider([ProviderConfigError("provider down")])
    with pytest.raises(ProviderConfigError, match="provider error"):
        run_pattern_react_agent(
            "paysim",
            RECORD,
            settings=_settings(pattern_agent_deterministic_fallback=False),
            provider=provider,
            tool_executors=rec.executors(),
            allow_deterministic_fallback=False,
        )
    assert rec.calls == []


def test_dataset_isolation_for_paysim_and_elliptic() -> None:
    for dataset_id in ("paysim", "elliptic"):
        rec = _Recorder(dataset_id, RECORD)
        result, _, _ = _run(
            [
                _tool_result(
                    [
                        ("get_case_subgraph", {"dataset_id": dataset_id, "record_id": RECORD}),
                        ("detect_aml_patterns", {"dataset_id": dataset_id, "record_id": RECORD}),
                    ]
                ),
                _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Isolated."})),
            ],
            dataset_id=dataset_id,
            recorder=rec,
        )
        assert {call["dataset_id"] for _, call in rec.calls} == {dataset_id}
        assert result.dataset_id == dataset_id
        assert result.pattern_report.dataset_id.value == dataset_id
        assert all(f.dataset_id.value == dataset_id for f in result.detected_patterns)


def test_cross_dataset_tool_access_is_denied() -> None:
    result, rec, _ = _run(
        [
            _tool_result(
                [("get_case_subgraph", {"dataset_id": "elliptic", "record_id": RECORD})],
                prefix="cross",
            ),
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Same dataset only."})),
        ],
        dataset_id="paysim",
    )
    first = result.execution_trace[0]["tool_calls"][0]
    assert first["status"] == "error"
    assert "Cross-dataset" in first["error"]
    assert "get_case_subgraph" not in rec.names()
    assert result.final_status == "completed"
    assert result.dataset_id == "paysim"
    assert result.graph_observations == {}


def test_evidence_grounding_drops_invented_patterns() -> None:
    result, _, _ = _run(
        [
            _tool_result([("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(
                json.dumps(
                    {
                        "detected_patterns": ["LAYERING", "MONEY_MULE_RING"],
                        "summary": "Layering with a mule ring.",
                    }
                )
            ),
        ]
    )
    assert [f.pattern_type.value for f in result.detected_patterns] == ["LAYERING"]
    assert result.llm_declared_pattern_types == ["LAYERING", "MONEY_MULE_RING"]
    assert any("MONEY_MULE_RING" in item for item in result.investigation_limitations)


def test_react_agent_refuses_cross_dataset_grounding() -> None:
    rec = _Recorder("paysim", RECORD)

    def wrong_dataset(dataset_id: str, record_id: str) -> dict[str, Any]:
        return _pattern_payload("elliptic", record_id)

    executors = rec.executors()
    executors["detect_aml_patterns"] = wrong_dataset
    with pytest.raises(ProviderConfigError, match="does not match the requested dataset"):
        run_pattern_react_agent(
            "paysim",
            RECORD,
            settings=_settings(),
            provider=_ScriptedProvider([ProviderConfigError("down")]),
            tool_executors=executors,
        )


def test_groq_mock_transport_multi_step_react_loop() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests.append(body)
        if len(requests) == 1:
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
                                        "id": "call_subgraph",
                                        "type": "function",
                                        "function": {
                                            "name": "get_case_subgraph",
                                            "arguments": json.dumps(
                                                {"dataset_id": "paysim", "record_id": RECORD, "hops": 2}
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"detected_patterns": ["LAYERING"], "summary": "Grounded via Groq."}
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10},
            },
        )

    provider = GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key=SECRET,
        model="groq-react-model",
        transport=httpx.MockTransport(handler),
    )
    rec = _Recorder()
    result = run_pattern_react_agent(
        "paysim",
        RECORD,
        settings=_settings(),
        provider=provider,
        tool_executors=rec.executors(),
    )
    assert result.final_status == "completed"
    assert result.provider == "groq"
    assert result.requested_provider == "groq"
    assert result.model == "groq-react-model"
    assert result.requested_model == "groq-react-model"
    assert result.prompt_tokens == 50
    assert result.completion_tokens == 18
    assert len(result.execution_trace) == 2
    assert requests[1]["messages"][-1]["role"] == "tool"
    assert SECRET not in json.dumps(result.model_dump(mode="json"))


def test_pattern_agent_mode_defaults_to_deterministic_and_skips_react(monkeypatch: pytest.MonkeyPatch) -> None:
    from agents.graph import run_investigation
    from tests.unit.test_agents_deterministic import _sample_paysim_assessment

    settings = _settings()
    assert settings.pattern_agent_mode == "deterministic"

    import agents.pattern_react_agent as react_module

    def must_not_run(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("ReAct agent must not run in deterministic mode")

    monkeypatch.setattr(react_module, "run_pattern_react_agent", must_not_run)
    result = run_investigation(
        _sample_paysim_assessment(),
        settings=settings,
        persist=False,
    )
    assert "pattern_analysis" not in result
    assert result["pattern_agent_mode"] == "deterministic"
    assert result["final_report"] is not None
    assert result["execution_mode"] == "deterministic"


def test_langgraph_react_mode_invokes_agent_and_preserves_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from agents.graph import run_investigation
    from tests.unit.test_agents_deterministic import _sample_paysim_assessment

    assessment = _sample_paysim_assessment()
    rec = _Recorder()
    captured: dict[str, Any] = {}

    def fake_agent(
        dataset_id: str,
        record_id: str,
        *,
        settings: Settings,
        provider: BaseLLMProvider,
    ) -> PatternAnalysisResult:
        captured["dataset_id"] = dataset_id
        captured["record_id"] = record_id
        captured["provider"] = provider.provider_name
        return run_pattern_react_agent(
            dataset_id,
            record_id,
            settings=settings,
            provider=_ScriptedProvider([ProviderConfigError("unused")]),
            tool_executors=rec.executors(),
        )

    import agents.pattern_react_agent as react_module

    monkeypatch.setattr(react_module, "run_pattern_react_agent", fake_agent)
    settings = _settings(pattern_agent_mode="react")
    result = run_investigation(assessment, settings=settings, persist=False)

    assert captured == {
        "dataset_id": "paysim",
        "record_id": assessment.record_id,
        "provider": "deterministic",
    }
    assert result["pattern_agent_mode"] == "react"
    assert result["pattern_analysis"]["deterministic_fallback_used"] is True
    assert result["final_report"]["typology_mapping"]
    assert PATTERN_AGENT_TOOL_NAMES == (
        "get_case_subgraph",
        "detect_aml_patterns",
        "get_typology_rules",
    )


def test_invalid_json_final_answer_is_not_a_successful_react_result() -> None:
    result, _, _ = _run(
        [
            _tool_result([("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result("Layering through accounts C100 and C900."),
        ]
    )
    assert result.final_status == "invalid_final_answer"
    assert result.deterministic_fallback_used is False
    assert result.analyst_interpretation is None
    assert result.llm_declared_pattern_types == []
    assert [f.pattern_type.value for f in result.detected_patterns] == ["LAYERING"]
    assert any("not a valid JSON object" in item for item in result.investigation_limitations)
    # No invented evidence from the unparsed prose can reach the evidence references.
    assert {node for ref in result.evidence_references for node in ref.involved_nodes} == {
        "C100",
        "C200",
    }


def test_successful_react_reports_effective_and_requested_provider_identity() -> None:
    result, _, _ = _run(
        [
            _tool_result([("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result(json.dumps({"detected_patterns": ["LAYERING"], "summary": "Done."})),
        ]
    )
    assert result.final_status == "completed"
    assert result.deterministic_fallback_used is False
    assert result.provider == "fake_react"
    assert result.requested_provider == "fake_react"
    assert result.fallback_reason is None


def test_unavailable_provider_fallback_metadata_is_explicit() -> None:
    result, _, provider = _run([_final_result("{}")], available=False)
    assert provider.calls == []
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.requested_provider == "fake_react"
    assert result.fallback_reason is not None
    assert "unavailable" in result.fallback_reason


def test_in_loop_provider_error_sets_fallback_reason() -> None:
    result, _, _ = _run([ProviderConfigError("simulated mid-loop outage")])
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.requested_provider == "fake_react"
    assert result.fallback_reason is not None
    assert "simulated mid-loop outage" in result.fallback_reason
    # The reason is a real field, not only free text inside the summary.
    assert result.decision_summary.startswith("Deterministic fallback:")


def test_missing_final_answer_fields_use_safe_defaults() -> None:
    result, _, _ = _run(
        [
            _tool_result([("detect_aml_patterns", {"dataset_id": "paysim", "record_id": RECORD})]),
            _final_result("{}"),
        ]
    )
    assert result.final_status == "completed"
    assert result.analyst_interpretation is None
    assert result.llm_declared_pattern_types == []
    assert [f.pattern_type.value for f in result.detected_patterns] == ["LAYERING"]
    assert all(ref.case_id == RECORD for ref in result.evidence_references)
