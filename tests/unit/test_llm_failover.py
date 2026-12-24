"""Mock-HTTP tests for Groq -> Gemini (429 only) -> deterministic failover."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from agents.nodes._common import run_structured_step
from agents.providers.base import (
    ConversationMessage,
    ToolChoice,
    ToolDefinition,
)
from agents.providers.factory import create_llm_provider
from agents.providers.failover import FailoverLLMProvider
from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.providers.gemini_primary import GeminiPrimaryProvider
from agents.providers.groq_adapter import GroqLLMProvider
from agents.react_runtime import ReActRuntime, ReActTool
from core.config import Settings
from core.exceptions import (
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderUnavailableError,
)
from domain.enums import LLMProviderKind

GROQ_SECRET = "gsk-groq-secret-never-leak"
GEMINI_SECRET = "gemini-secret-never-leak"
GROQ_MODEL = "groq-test-model"
GEMINI_MODEL = "gemini-test-model"


class _SampleOutput(BaseModel):
    risk_summary: str
    score: float


def _groq(handler: Any, **kwargs: Any) -> GroqLLMProvider:
    kwargs.setdefault("max_retries", 0)
    return GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key=GROQ_SECRET,
        model=GROQ_MODEL,
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def _gemini(handler: Any, **kwargs: Any) -> GeminiLLMProvider:
    return GeminiLLMProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=GEMINI_SECRET,
        model=GEMINI_MODEL,
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def _chain(
    groq_handler: Any,
    gemini_handler: Any | None = None,
) -> FailoverLLMProvider:
    return FailoverLLMProvider(
        primary=_groq(groq_handler),
        secondary=_gemini(gemini_handler) if gemini_handler is not None else None,
    )


def _structured_response(payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        },
    )


def _tool_call_response(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "tool_calls",
) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 13, "completion_tokens": 5},
        },
    )


def _raw_tool_call(
    call_id: str,
    *,
    name: str = "lookup_case",
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments or {"record_id": "r1"}),
        },
    }


def _tool_definitions() -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="lookup_case",
            description="Lookup one case.",
            parameters={
                "type": "object",
                "properties": {"record_id": {"type": "string"}},
                "required": ["record_id"],
                "additionalProperties": False,
            },
        )
    ]


def _react_tool(executed: list[str]) -> ReActTool:
    def executor(record_id: str) -> dict[str, Any]:
        executed.append(record_id)
        return {"value": 1, "record_id": record_id}

    return ReActTool(definition=_tool_definitions()[0], executor=executor)


def test_groq_success_stays_primary_and_does_not_call_gemini() -> None:
    groq_calls = 0
    gemini_calls = 0

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return _structured_response({"risk_summary": "Groq primary", "score": 80.0})

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _structured_response({"risk_summary": "Gemini", "score": 10.0})

    result = _chain(groq_handler, gemini_handler).complete_structured_with_metadata(
        "sys", "usr", _SampleOutput
    )
    assert result.provider == "groq"
    assert result.requested_provider == "groq"
    assert result.actual_provider == "groq"
    assert result.deterministic_fallback is False
    assert result.content == {"risk_summary": "Groq primary", "score": 80.0}
    assert result.model == GROQ_MODEL
    assert groq_calls == 1
    assert gemini_calls == 0


def test_groq_429_switches_to_gemini_for_structured_completion() -> None:
    groq_calls = 0
    gemini_calls = 0
    captured: dict[str, Any] = {}

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(429, text="rate limit exceeded")

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        captured["path"] = request.url.path
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _structured_response({"risk_summary": "Gemini recovery", "score": 72.0})

    chain = _chain(groq_handler, gemini_handler)
    result = chain.complete_structured_with_metadata("sys", "usr", _SampleOutput)
    assert groq_calls == 1
    assert gemini_calls == 1
    assert result.provider == "gemini"
    assert result.requested_provider == "groq"
    assert result.actual_provider == "gemini"
    assert result.deterministic_fallback is False
    assert result.model == GEMINI_MODEL
    assert result.content == {"risk_summary": "Gemini recovery", "score": 72.0}
    assert captured["path"] == "/v1beta/openai/chat/completions"
    assert captured["auth"] == f"Bearer {GEMINI_SECRET}"
    assert captured["body"]["model"] == GEMINI_MODEL
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert captured["body"]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    parsed = chain.complete_structured("sys2", "usr2", _SampleOutput)
    assert parsed.risk_summary == "Gemini recovery"


def test_chain_is_sticky_within_investigation_and_resets_for_new_investigation() -> None:
    groq_calls = 0
    gemini_calls = 0

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(429, text="rate limit")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _structured_response({"risk_summary": "Gemini", "score": 50.0})

    chain = _chain(groq_handler, gemini_handler)
    first = chain.complete_structured_with_metadata("s1", "u1", _SampleOutput)
    second = chain.complete_structured_with_metadata("s2", "u2", _SampleOutput)
    assert first.actual_provider == "gemini"
    assert second.actual_provider == "gemini"
    assert groq_calls == 1
    assert gemini_calls == 2

    groq_calls = 0
    gemini_calls = 0
    new_chain = _chain(groq_handler, gemini_handler)
    third = new_chain.complete_structured_with_metadata("s3", "u3", _SampleOutput)
    assert third.actual_provider == "gemini"
    assert groq_calls == 1
    assert gemini_calls == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
def test_groq_non_rate_limit_http_errors_do_not_switch_to_gemini(status: int) -> None:
    groq_calls = 0
    gemini_calls = 0

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(status, text="invalid request")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _structured_response({"risk_summary": "Gemini", "score": 1.0})

    with pytest.raises(ProviderRequestError):
        _chain(groq_handler, gemini_handler).complete_structured_with_metadata(
            "sys",
            "usr",
            _SampleOutput,
            context_payload={"risk_summary": "det", "score": 1.0},
        )
    assert groq_calls == 1
    assert gemini_calls == 0


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_groq_server_errors_do_not_switch_to_gemini(status: int) -> None:
    groq_calls = 0
    gemini_calls = 0

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(status, text="upstream failure")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _structured_response({"risk_summary": "Gemini", "score": 1.0})

    with pytest.raises(ProviderUnavailableError):
        _chain(groq_handler, gemini_handler).complete_structured_with_metadata(
            "sys",
            "usr",
            _SampleOutput,
            context_payload={"risk_summary": "det", "score": 1.0},
        )
    assert groq_calls == 1
    assert gemini_calls == 0


def test_groq_timeout_does_not_switch_to_gemini() -> None:
    gemini_calls = 0

    def groq_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _structured_response({"risk_summary": "Gemini", "score": 1.0})

    with pytest.raises(ProviderUnavailableError, match="timed out"):
        _chain(groq_handler, gemini_handler).complete_structured_with_metadata(
            "sys",
            "usr",
            _SampleOutput,
            context_payload={"risk_summary": "det", "score": 1.0},
        )
    assert gemini_calls == 0


def test_groq_429_gemini_429_uses_explicit_deterministic_structured_fallback() -> None:
    groq_calls = 0
    gemini_calls = 0

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(429, text="rate limit")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return httpx.Response(429, text="quota exhausted")

    chain = _chain(groq_handler, gemini_handler)
    result = chain.complete_structured_with_metadata(
        "sys",
        "usr",
        _SampleOutput,
        context_payload={"risk_summary": "Deterministic summary", "score": 33.0},
    )
    assert groq_calls == 1
    assert gemini_calls == 1
    assert result.provider == "deterministic"
    assert result.actual_provider == "deterministic"
    assert result.requested_provider == "groq"
    assert result.deterministic_fallback is True
    assert result.model == "deterministic"
    assert result.content == {"risk_summary": "Deterministic summary", "score": 33.0}
    assert result.fallback_reason is not None
    assert "HTTP 429" in result.fallback_reason
    assert "ProviderRateLimitError" in result.fallback_reason
    assert "deterministic fallback used" in result.fallback_reason


def test_groq_429_gemini_malformed_response_is_never_a_gemini_success() -> None:
    def groq_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "{not json"}}]},
        )

    result = _chain(groq_handler, gemini_handler).complete_structured_with_metadata(
        "sys",
        "usr",
        _SampleOutput,
        context_payload={"risk_summary": "Deterministic", "score": 12.0},
    )
    assert result.provider == "deterministic"
    assert result.actual_provider == "deterministic"
    assert result.requested_provider == "groq"
    assert result.deterministic_fallback is True
    assert result.fallback_reason is not None
    assert "ProviderUnavailableError" in result.fallback_reason


def test_groq_429_gemini_500_structured_fallback_logs_without_secrets_or_data(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def groq_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="SENSITIVE-ACCOUNT-999")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="TRANSACTION-SECRET-123")

    with caplog.at_level(logging.WARNING, logger="agents.providers.failover"):
        result = _chain(groq_handler, gemini_handler).complete_structured_with_metadata(
            "SENSITIVE-PROMPT-TEXT",
            "SENSITIVE-USER-TEXT",
            _SampleOutput,
            context_payload={"risk_summary": "Deterministic", "score": 12.0},
        )
    assert result.provider == "deterministic"
    assert result.deterministic_fallback is True
    assert result.fallback_reason is not None
    assert "SENSITIVE-ACCOUNT-999" not in result.fallback_reason
    assert "TRANSACTION-SECRET-123" not in result.fallback_reason

    events = [
        record.extra_fields
        for record in caplog.records
        if getattr(record, "extra_fields", None)
    ]
    assert {event["event"] for event in events} >= {
        "llm_provider_switch",
        "llm_provider_fallback",
    }
    switch_event = next(e for e in events if e["event"] == "llm_provider_switch")
    assert switch_event["from_provider"] == "groq"
    assert switch_event["to_provider"] == "gemini"
    assert switch_event["error_class"] == "ProviderRateLimitError"
    serialized = caplog.text + json.dumps(events, default=str)
    for forbidden in (
        GROQ_SECRET,
        GEMINI_SECRET,
        "SENSITIVE-ACCOUNT-999",
        "TRANSACTION-SECRET-123",
        "SENSITIVE-PROMPT-TEXT",
        "SENSITIVE-USER-TEXT",
    ):
        assert forbidden not in serialized


def test_groq_429_gemini_400_request_error_does_not_fall_back_to_deterministic() -> None:
    def groq_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="invalid Gemini request")

    with pytest.raises(ProviderRequestError):
        _chain(groq_handler, gemini_handler).complete_structured_with_metadata(
            "sys",
            "usr",
            _SampleOutput,
            context_payload={"risk_summary": "Deterministic", "score": 12.0},
        )


def test_groq_429_without_gemini_or_context_payload_fails_explicitly() -> None:
    def groq_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    chain = _chain(groq_handler, None)
    with pytest.raises(ProviderUnavailableError) as exc_info:
        chain.complete_structured_with_metadata("sys", "usr", _SampleOutput)
    message = str(exc_info.value)
    assert "secondary provider is not configured" in message
    assert "deterministic fallback is unavailable" in message
    assert GROQ_SECRET not in message

    result = chain.complete_structured_with_metadata(
        "sys",
        "usr",
        _SampleOutput,
        context_payload={"risk_summary": "Deterministic", "score": 12.0},
    )
    assert result.actual_provider == "deterministic"
    assert result.deterministic_fallback is True


def test_failover_blocks_unsigned_groq_history_on_second_turn_429() -> None:
    groq_calls = 0
    gemini_calls = 0
    executed: list[str] = []

    def groq_handler(request: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if groq_calls == 1:
            assert [m["role"] for m in body["messages"]] == ["system", "user"]
            return _tool_call_response(tool_calls=[_raw_tool_call("call_groq_1")])
        return httpx.Response(429, text="rate limit mid-investigation")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return _tool_call_response(content="gemini final answer", finish_reason="stop")

    runtime = ReActRuntime(
        provider=_chain(groq_handler, gemini_handler),
        tools=[_react_tool(executed)],
        max_iterations=4,
    )
    result = runtime.run(
        system_prompt="System prompt exact",
        user_message="User prompt exact",
    )
    assert result.status == "provider_error"
    assert result.final_answer is None
    assert "thought_signature" in str(result.error_message)
    assert result.providers_used == ["groq"]
    assert executed == ["r1"]
    assert groq_calls == 2
    assert gemini_calls == 0


def test_first_turn_groq_429_switches_to_gemini_and_executes_tool_once() -> None:
    groq_calls = 0
    gemini_calls = 0
    gemini_requests: list[dict[str, Any]] = []
    executed: list[str] = []

    def groq_handler(_: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(429, text="rate limit")

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        gemini_requests.append(body)
        if gemini_calls == 1:
            call = _raw_tool_call("call_gemini_1")
            call["extra_content"] = {"google": {"thought_signature": "sig-gemini-turn1"}}
            return _tool_call_response(tool_calls=[call])
        return _tool_call_response(content="gemini done", finish_reason="stop")

    runtime = ReActRuntime(
        provider=_chain(groq_handler, gemini_handler),
        tools=[_react_tool(executed)],
        max_iterations=4,
    )
    result = runtime.run(system_prompt="System", user_message="User")
    assert result.status == "completed"
    assert result.provider == "gemini"
    assert result.requested_provider == "groq"
    assert result.actual_provider == "gemini"
    assert result.providers_used == ["gemini"]
    assert executed == ["r1"]
    assert groq_calls == 1
    assert gemini_calls == 2

    first_messages = gemini_requests[0]["messages"]
    assert first_messages == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "User"},
    ]
    second_messages = gemini_requests[1]["messages"]
    assert [m["role"] for m in second_messages] == ["system", "user", "assistant", "tool"]
    assert second_messages[2]["tool_calls"][0]["id"] == "call_gemini_1"
    assert second_messages[3]["tool_call_id"] == "call_gemini_1"
    assert json.loads(second_messages[3]["content"]) == {"value": 1, "record_id": "r1"}


def test_tool_path_groq_429_and_gemini_failure_is_provider_error_not_fake_success() -> None:
    executed: list[str] = []

    def groq_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="quota exhausted")

    runtime = ReActRuntime(
        provider=_chain(groq_handler, gemini_handler),
        tools=[_react_tool(executed)],
        max_iterations=3,
    )
    result = runtime.run(system_prompt="System", user_message="User")
    assert result.status == "provider_error"
    assert result.final_answer is None
    assert result.provider == "groq"
    assert result.requested_provider == "groq"
    assert result.actual_provider is None
    assert result.deterministic_fallback is False
    assert result.error_message is not None
    assert "gemini fallback failed (ProviderRateLimitError)" in result.error_message
    assert executed == []


def test_tool_path_gemini_malformed_response_raises_without_success() -> None:
    def groq_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    def gemini_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": None}}]},
        )

    executed: list[str] = []
    runtime = ReActRuntime(
        provider=_chain(groq_handler, gemini_handler),
        tools=[_react_tool(executed)],
        max_iterations=3,
    )
    result = runtime.run(system_prompt="System", user_message="User")
    assert result.status == "provider_error"
    assert result.actual_provider is None
    assert result.error_message is not None
    assert "ProviderUnavailableError" in result.error_message
    assert executed == []


def test_gemini_adapter_normalizes_unsafe_tool_call_id_only_in_request_copy() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _tool_call_response(content="ok", finish_reason="stop")

    assistant_message = ConversationMessage(
        role="assistant",
        content=None,
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "lookup_case",
                    "arguments": {"record_id": "r1"},
                },
                "extra_content": {"google": {"thought_signature": "sig-normalized-001"}},
            }
        ],
    )
    messages = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
        assistant_message,
        ConversationMessage.tool_result("c1", json.dumps({"value": 1})),
    ]
    result = _gemini(handler).complete_with_tools(
        messages=messages,
        tools=_tool_definitions(),
        tool_choice=ToolChoice(mode="auto"),
    )
    assert result.content == "ok"
    assert assistant_message.tool_calls is not None
    assert assistant_message.tool_calls[0].id == "c1"
    assert messages[3].tool_call_id == "c1"

    sent = captured["body"]["messages"]
    mapped_call_id = sent[2]["tool_calls"][0]["id"]
    assert mapped_call_id != "c1"
    assert mapped_call_id.startswith("call_")
    assert sent[3]["tool_call_id"] == mapped_call_id
    assert sent[2]["tool_calls"][0]["function"]["name"] == "lookup_case"
    assert json.loads(sent[2]["tool_calls"][0]["function"]["arguments"]) == {
        "record_id": "r1"
    }
    assert json.loads(sent[3]["content"]) == {"value": 1}
    assert sent[0] == {"role": "system", "content": "System"}
    assert sent[1] == {"role": "user", "content": "User"}


@pytest.mark.parametrize(
    ("status", "expected_error"),
    [
        (400, ProviderRequestError),
        (401, ProviderRequestError),
        (403, ProviderRequestError),
        (422, ProviderRequestError),
        (429, ProviderRateLimitError),
        (500, ProviderUnavailableError),
        (503, ProviderUnavailableError),
    ],
)
def test_gemini_adapter_classifies_http_errors_without_leaking_key(
    status: int,
    expected_error: type[Exception],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="provider error")

    with pytest.raises(expected_error) as exc_info:
        _gemini(handler).complete_structured("sys", "usr", _SampleOutput)
    assert GEMINI_SECRET not in str(exc_info.value)


def test_gemini_adapter_timeout_and_malformed_structured_response() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ProviderUnavailableError, match="timed out"):
        _gemini(timeout_handler).complete_structured("sys", "usr", _SampleOutput)

    def bad_json_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "{bad json"}}]},
        )

    with pytest.raises(ProviderUnavailableError, match="invalid JSON"):
        _gemini(bad_json_handler).complete_structured("sys", "usr", _SampleOutput)

    def bad_schema_handler(_: httpx.Request) -> httpx.Response:
        return _structured_response({"wrong_field": 1})

    with pytest.raises(ProviderUnavailableError, match="schema validation"):
        _gemini(bad_schema_handler).complete_structured("sys", "usr", _SampleOutput)


def test_structured_step_telemetry_distinguishes_requested_actual_and_fallback() -> None:
    def groq_429(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    def gemini_429(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="quota exhausted")

    model_out, usage = run_structured_step(
        _chain(groq_429, gemini_429),
        system_prompt="sys",
        user_prompt_context={"record_id": "r1"},
        response_model=_SampleOutput,
        deterministic_payload={"risk_summary": "Deterministic", "score": 21.0},
    )
    assert model_out.risk_summary == "Deterministic"
    assert usage is not None
    assert usage["provider"] == "deterministic"
    assert usage["requested_provider"] == "groq"
    assert usage["actual_provider"] == "deterministic"
    assert usage["deterministic_fallback"] is True
    assert usage["mode"] == "deterministic_fallback"
    assert usage["fallback_reason"] is not None

    def gemini_ok(_: httpx.Request) -> httpx.Response:
        return _structured_response({"risk_summary": "Gemini", "score": 44.0})

    model_out_2, usage_2 = run_structured_step(
        _chain(groq_429, gemini_ok),
        system_prompt="sys",
        user_prompt_context={"record_id": "r1"},
        response_model=_SampleOutput,
        deterministic_payload={"risk_summary": "Deterministic", "score": 21.0},
    )
    assert model_out_2.risk_summary == "Gemini"
    assert usage_2 is not None
    assert usage_2["provider"] == "gemini"
    assert usage_2["requested_provider"] == "groq"
    assert usage_2["actual_provider"] == "gemini"
    assert usage_2["deterministic_fallback"] is False
    assert usage_2["mode"] == "llm"
    assert usage_2["fallback_reason"] is None


def test_factory_builds_gemini_primary_and_validates_settings() -> None:
    base = {
        "_env_file": None,
        "llm_provider": LLMProviderKind.GEMINI,
        "gemini_api_key": GEMINI_SECRET,
        "gemini_model": GEMINI_MODEL,
    }
    provider = create_llm_provider(Settings(**base))
    assert isinstance(provider, GeminiPrimaryProvider)
    assert provider.provider_name == "gemini"
    assert provider._gemini.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert provider._gemini.model == GEMINI_MODEL

    with pytest.raises(ProviderConfigError, match="GEMINI_MODEL must be set"):
        create_llm_provider(Settings(**{**base, "gemini_model": None}))
    with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY must be set"):
        create_llm_provider(Settings(**{**base, "gemini_api_key": None}))
