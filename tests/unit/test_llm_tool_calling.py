"""Phase B unit tests for native LLM tool calling (Groq adapter)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from agents.aml_tools import CLOSED_COPILOT_TOOLS, build_function_tool_schemas, build_tool_json_schemas
from agents.providers.base import (
    MAX_CONVERSATION_MESSAGES,
    MAX_MESSAGE_CHARS,
    ConversationMessage,
    ToolCall,
    ToolChoice,
    ToolDefinition,
)
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.groq_adapter import GroqLLMProvider
from agents.providers.ollama_adapter import OllamaLLMProvider
from agents.providers.openai_adapter import OpenAILLMProvider
from core.exceptions import ProviderConfigError

SECRET = "gsk-secret-never-leak"


def _tools() -> list[dict[str, Any]]:
    return build_function_tool_schemas()


def _groq(handler: Any, **kwargs: Any) -> GroqLLMProvider:
    kwargs.setdefault("sleep", lambda _seconds: None)
    return GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key=SECRET,
        model="groq-test-model",
        transport=httpx.MockTransport(handler),
        timeout_seconds=7,
        **kwargs,
    )


def _tool_call_payload(
    call_id: str = "call_abc123",
    name: str = "get_case_subgraph",
    arguments: str = '{"dataset_id":"paysim","record_id":"ps_123","hops":2}',
) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _response(message: dict[str, Any], finish_reason: str = "tool_calls") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 31, "completion_tokens": 19},
        },
    )


def test_closed_tool_schemas_convert_to_groq_function_format() -> None:
    flat = build_tool_json_schemas()
    wrapped = build_function_tool_schemas()
    assert [t["name"] for t in flat] == list(CLOSED_COPILOT_TOOLS)
    assert len(wrapped) == len(flat)
    for item, schema in zip(wrapped, flat, strict=True):
        assert item["type"] == "function"
        assert item["function"]["name"] == schema["name"]
        assert item["function"]["parameters"] == schema["parameters"]
        assert item["function"]["parameters"]["additionalProperties"] is False
        definition = ToolDefinition.from_schema(item)
        assert definition.name == schema["name"]
        assert definition.to_openai_tool() == item
    subgraph = next(d for d in wrapped if d["function"]["name"] == "get_case_subgraph")
    assert set(subgraph["function"]["parameters"]["required"]) == {"dataset_id", "record_id"}
    assert set(subgraph["function"]["parameters"]["properties"]) == {"dataset_id", "record_id", "hops"}


def test_groq_single_tool_call_request_and_response() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_tool_call_payload()],
            }
        )

    provider = _groq(handler)
    assert provider.supports_tool_calling is True
    result = provider.complete_with_tools(
        messages=[
            ConversationMessage.system("You are an AML analyst."),
            ConversationMessage.user("Inspect this PaySim case."),
        ],
        tools=_tools(),
        tool_choice="auto",
    )

    assert captured["path"] == "/openai/v1/chat/completions"
    assert captured["auth"] == f"Bearer {SECRET}"
    body = captured["body"]
    assert body["model"] == "groq-test-model"
    assert body["tool_choice"] == "auto"
    assert body["tools"][0]["type"] == "function"
    assert "response_format" not in body
    assert body["messages"] == [
        {"role": "system", "content": "You are an AML analyst."},
        {"role": "user", "content": "Inspect this PaySim case."},
    ]

    assert result.has_tool_calls is True
    assert result.content is None
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.id == "call_abc123"
    assert call.type == "function"
    assert call.function.name == "get_case_subgraph"
    assert call.function.arguments == {"dataset_id": "paysim", "record_id": "ps_123", "hops": 2}
    assert result.metadata.provider == "groq"
    assert result.metadata.model == "groq-test-model"
    assert result.metadata.prompt_tokens == 31
    assert result.metadata.completion_tokens == 19
    assert result.metadata.finish_reason == "tool_calls"
    assert result.metadata.latency_ms is not None and result.metadata.latency_ms >= 0.0


def test_groq_multiple_tool_calls_preserve_ids_and_arguments() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    _tool_call_payload("call_1", "get_case_subgraph", '{"dataset_id":"paysim","record_id":"r1"}'),
                    _tool_call_payload("call_2", "detect_aml_patterns", '{"dataset_id":"elliptic","record_id":"230425980"}'),
                    _tool_call_payload("call_3", "get_typology_rules", "{}"),
                ],
            }
        )

    result = _groq(handler).complete_with_tools(
        messages=[ConversationMessage.user("Inspect both cases.")],
        tools=_tools(),
    )
    assert [c.id for c in result.tool_calls] == ["call_1", "call_2", "call_3"]
    assert [c.function.name for c in result.tool_calls] == [
        "get_case_subgraph",
        "detect_aml_patterns",
        "get_typology_rules",
    ]
    assert result.tool_calls[1].function.arguments == {"dataset_id": "elliptic", "record_id": "230425980"}
    assert result.tool_calls[2].function.arguments == {}


def test_groq_tool_result_round_trip_and_final_assistant_message() -> None:
    requests: list[dict[str, Any]] = []
    assistant_call = ToolCall.model_validate(
        {
            "id": "call_roundtrip",
            "type": "function",
            "function": {
                "name": "detect_aml_patterns",
                "arguments": {"dataset_id": "paysim", "record_id": "ps_123"},
            },
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests.append(body)
        if len(requests) == 1:
            return _response(
                {"role": "assistant", "content": None, "tool_calls": [_tool_call_payload("call_roundtrip", "detect_aml_patterns", '{"dataset_id":"paysim","record_id":"ps_123"}')]}
            )
        return _response(
            {"role": "assistant", "content": "Layering patterns were found."},
            finish_reason="stop",
        )

    provider = _groq(handler)
    tools = _tools()
    first = provider.complete_with_tools(
        messages=[
            ConversationMessage.system("Use tools."),
            ConversationMessage.user("Check patterns."),
        ],
        tools=tools,
    )
    assert first.has_tool_calls

    tool_payload = {"patterns_detected": ["LAYERING"], "pattern_counts": {"LAYERING": 1}}
    second = provider.complete_with_tools(
        messages=[
            ConversationMessage.system("Use tools."),
            ConversationMessage.user("Check patterns."),
            first.assistant_message(),
            ConversationMessage.tool_result(
                tool_call_id=first.tool_calls[0].id,
                content=json.dumps(tool_payload),
            ),
        ],
        tools=tools,
    )

    second_messages = requests[1]["messages"]
    assert second_messages[2]["role"] == "assistant"
    assert second_messages[2]["tool_calls"][0]["id"] == "call_roundtrip"
    assert second_messages[2]["tool_calls"][0]["function"]["name"] == "detect_aml_patterns"
    assert json.loads(second_messages[2]["tool_calls"][0]["function"]["arguments"]) == {
        "dataset_id": "paysim",
        "record_id": "ps_123",
    }
    assert second_messages[3] == {
        "role": "tool",
        "tool_call_id": "call_roundtrip",
        "content": json.dumps(tool_payload),
    }
    assert assistant_call.function.name == "detect_aml_patterns"
    assert second.has_tool_calls is False
    assert second.content == "Layering patterns were found."
    assert second.tool_calls == []
    assert second.metadata.finish_reason == "stop"


def test_groq_named_tool_choice_and_invalid_choice() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _response({"role": "assistant", "content": "done"}, finish_reason="stop")

    provider = _groq(handler)
    result = provider.complete_with_tools(
        messages=[ConversationMessage.user("Check rules.")],
        tools=_tools(),
        tool_choice=ToolChoice(mode="function", name="get_typology_rules"),
    )
    assert result.content == "done"
    assert captured["body"]["tool_choice"] == {
        "type": "function",
        "function": {"name": "get_typology_rules"},
    }

    with pytest.raises(ProviderConfigError, match="unknown tool"):
        provider.complete_with_tools(
            messages=[ConversationMessage.user("Check rules.")],
            tools=_tools(),
            tool_choice={"type": "function", "function": {"name": "drop_tables"}},
        )
    with pytest.raises(ProviderConfigError, match="Unsupported tool_choice"):
        provider.complete_with_tools(
            messages=[ConversationMessage.user("Check rules.")],
            tools=_tools(),
            tool_choice="always",
        )


def test_groq_rejects_disallowed_tool_name_and_argument_errors() -> None:
    def unknown_tool(_: httpx.Request) -> httpx.Response:
        return _response(
            {"role": "assistant", "content": None, "tool_calls": [_tool_call_payload(name="run_shell")]}
        )

    with pytest.raises(ProviderConfigError, match="disallowed tool 'run_shell'") as exc_info:
        _groq(unknown_tool).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )
    assert SECRET not in str(exc_info.value)

    def missing_required(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_tool_call_payload(arguments='{"dataset_id":"paysim"}')],
            }
        )

    with pytest.raises(ProviderConfigError, match="missing required arguments: record_id"):
        _groq(missing_required).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )

    def unknown_argument(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    _tool_call_payload(
                        arguments='{"dataset_id":"paysim","record_id":"r1","sql":"DROP TABLE"}'
                    )
                ],
            }
        )

    with pytest.raises(ProviderConfigError, match="unknown arguments: sql"):
        _groq(unknown_argument).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )

    def wrong_type(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    _tool_call_payload(
                        arguments='{"dataset_id":"paysim","record_id":"r1","hops":"two"}'
                    )
                ],
            }
        )

    with pytest.raises(ProviderConfigError, match="argument 'hops' must be of type 'integer'"):
        _groq(wrong_type).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )

    def bad_dataset(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_tool_call_payload(arguments='{"dataset_id":"paysim","record_id":"r1","hops":2,"extra":1}')],
            }
        )

    with pytest.raises(ProviderConfigError, match="unknown arguments: extra"):
        _groq(bad_dataset).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )


def test_groq_tool_response_missing_fields_and_invalid_shapes() -> None:
    bad_messages: list[tuple[dict[str, Any], str]] = [
        ({"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_typology_rules", "arguments": "{}"}}]}, "missing a non-empty 'id'"),
        ({"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"arguments": "{}"}}]}, "missing a non-empty function name"),
        ({"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_typology_rules"}}]}, "missing string JSON arguments"),
        ({"role": "assistant", "tool_calls": "not-a-list"}, "tool_calls must be a list"),
        ({"role": "assistant", "content": 123}, "content must be a string or null"),
        ({"role": "assistant", "content": None}, "neither assistant content nor tool calls"),
        ({"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_typology_rules", "arguments": "{}"}}, {"id": "c1", "type": "function", "function": {"name": "get_typology_rules", "arguments": "{}"}}]}, "duplicate tool call id"),
        ({"role": "assistant", "tool_calls": [{"id": "c1", "type": "other", "function": {"name": "get_typology_rules", "arguments": "{}"}}]}, "Unsupported Groq tool call type"),
        ({"role": "assistant", "tool_calls": ["not-a-dict"]}, "must be a JSON object"),
    ]
    for message, expected in bad_messages:
        def handler(_: httpx.Request, message: dict[str, Any] = message) -> httpx.Response:
            return _response(message)

        with pytest.raises(ProviderConfigError, match=expected):
            _groq(handler).complete_with_tools(
                messages=[ConversationMessage.user("hi")], tools=_tools()
            )

    def malformed_args(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "role": "assistant",
                "tool_calls": [_tool_call_payload(arguments="{not json")],
            }
        )

    with pytest.raises(ProviderConfigError, match="malformed JSON arguments") as exc_info:
        _groq(malformed_args).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )
    assert SECRET not in str(exc_info.value)

    def non_object_args(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "role": "assistant",
                "tool_calls": [_tool_call_payload(arguments='["not","an","object"]')],
            }
        )

    with pytest.raises(ProviderConfigError, match="must decode to a JSON object"):
        _groq(non_object_args).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )

    def bad_envelope(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(ProviderConfigError, match="unexpected response envelope"):
        _groq(bad_envelope).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )

    def bad_json(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json", headers={"content-type": "application/json"})

    with pytest.raises(ProviderConfigError, match="unexpected response envelope"):
        _groq(bad_json).complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )


def test_groq_tool_calling_http_errors_and_timeouts_do_not_leak_key() -> None:
    def unauthorized(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    def server_error(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream failure")

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    for handler, expected in (
        (unauthorized, "Groq HTTP request failed"),
        (server_error, "Groq HTTP request failed"),
        (timeout, "timed out after 7s"),
    ):
        with pytest.raises(ProviderConfigError, match=expected) as exc_info:
            _groq(handler).complete_with_tools(
                messages=[ConversationMessage.user("hi")], tools=_tools()
            )
        assert SECRET not in str(exc_info.value)
        assert "gsk-secret-never-leak" not in repr(exc_info.value)


def test_tool_validation_bounds_and_message_contracts() -> None:
    def ok_handler(_: httpx.Request) -> httpx.Response:
        return _response({"role": "assistant", "content": "ok"}, finish_reason="stop")

    provider = _groq(ok_handler)
    with pytest.raises(ProviderConfigError, match="At least one tool definition"):
        provider.complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=[]
        )
    with pytest.raises(ProviderConfigError, match="at least one message"):
        provider.complete_with_tools(messages=[], tools=_tools())
    with pytest.raises(ProviderConfigError, match="exceeds the maximum"):
        provider.complete_with_tools(
            messages=[ConversationMessage.user("x") for _ in range(MAX_CONVERSATION_MESSAGES + 1)],
            tools=_tools(),
        )
    with pytest.raises(ProviderConfigError, match="exceeds the maximum"):
        provider.complete_with_tools(
            messages=[ConversationMessage.user("x" * (MAX_MESSAGE_CHARS + 1))],
            tools=_tools(),
        )
    with pytest.raises(ProviderConfigError, match="Duplicate tool definition"):
        provider.complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools() + _tools()[:1]
        )
    with pytest.raises(ProviderConfigError, match="Invalid tool definition"):
        provider.complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=[{"type": "function", "function": {"name": "x"}}]
        )

    with pytest.raises(ValueError, match="requires non-empty tool_call_id"):
        ConversationMessage.tool_result("", "result")
    with pytest.raises(ValueError, match="requires content or tool_calls"):
        ConversationMessage(role="assistant")
    with pytest.raises(ValueError, match="cannot carry tool fields"):
        ConversationMessage(role="user", content="hi", tool_call_id="c1")
    with pytest.raises(ValueError, match="Tool name must match"):
        ToolDefinition(name="bad name!", parameters={"type": "object", "properties": {}})
    with pytest.raises(ValueError, match="ToolChoice name is required"):
        ToolChoice(mode="function")


def test_structured_completion_contract_stays_unchanged_for_groq() -> None:
    from pydantic import BaseModel

    class _Out(BaseModel):
        risk_summary: str
        score: float

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["response_format"] == {"type": "json_object"}
        assert "tools" not in body
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"risk_summary": "ok", "score": 5.0})}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        )

    provider = _groq(handler)
    parsed = provider.complete_structured("sys", "usr", _Out)
    assert parsed.risk_summary == "ok"
    envelope = provider.complete_structured_with_metadata("sys", "usr", _Out)
    assert envelope.provider == "groq"
    assert envelope.model == "groq-test-model"
    assert envelope.content == {"risk_summary": "ok", "score": 5.0}


def test_deterministic_and_other_providers_do_not_support_tool_calling() -> None:
    providers = [
        DeterministicLLMProvider(),
        OllamaLLMProvider(base_url="http://localhost:11434", model="m"),
        OpenAILLMProvider(base_url="https://api.openai.com/v1", api_key=SECRET, model="m"),
    ]
    for provider in providers:
        assert provider.supports_tool_calling is False
        with pytest.raises(ProviderConfigError, match="does not support native tool calling"):
            provider.complete_with_tools(
                messages=[ConversationMessage.user("hi")],
                tools=_tools(),
            )


def test_groq_429_respects_retry_after_header_and_retries_once() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "2.5"}, text="rate limit")
        return _response({"role": "assistant", "content": "ok"}, finish_reason="stop")

    sleeps: list[float] = []
    result = _groq(handler, sleep=sleeps.append).complete_with_tools(
        messages=[ConversationMessage.user("hi")], tools=_tools()
    )
    assert result.content == "ok"
    assert attempts == 2
    assert sleeps == [2.5]


def test_groq_429_respects_retry_after_http_date() -> None:
    attempts = 0
    retry_at = datetime.now(timezone.utc) + timedelta(seconds=10)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": format_datetime(retry_at, usegmt=True)},
                text="rate limit",
            )
        return _response({"role": "assistant", "content": "ok"}, finish_reason="stop")

    sleeps: list[float] = []
    result = _groq(handler, sleep=sleeps.append).complete_with_tools(
        messages=[ConversationMessage.user("hi")], tools=_tools()
    )
    assert result.content == "ok"
    assert attempts == 2
    assert len(sleeps) == 1
    assert 8.0 <= sleeps[0] <= 10.5


def test_groq_429_uses_provider_retry_hint_and_stops_after_single_retry() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "message": "Rate limit reached. Please try again in 14.9775s.",
                    "code": "rate_limit_exceeded",
                }
            },
        )

    sleeps: list[float] = []
    provider = _groq(handler, sleep=sleeps.append)
    with pytest.raises(ProviderConfigError, match=r"Groq HTTP 429 \(rate limit\)") as exc_info:
        provider.complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )
    assert attempts == 2
    assert sleeps == [14.9775]
    assert "try again in 14.9775s" in str(exc_info.value)
    assert SECRET not in str(exc_info.value)


def test_groq_429_retry_hint_above_cap_is_not_retried() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            json={"error": {"message": "Rate limit reached. Please try again in 14.9775s."}},
        )

    sleeps: list[float] = []
    provider = _groq(handler, sleep=sleeps.append, max_retry_wait_seconds=5.0)
    with pytest.raises(ProviderConfigError, match="not retrying") as exc_info:
        provider.complete_with_tools(
            messages=[ConversationMessage.user("hi")], tools=_tools()
        )
    assert attempts == 1
    assert sleeps == []
    assert "exceeds 5.000s" in str(exc_info.value)
    assert SECRET not in str(exc_info.value)


def test_groq_429_without_hint_uses_default_wait_not_immediate_retry() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, text="rate limited")
        return _response({"role": "assistant", "content": "ok"}, finish_reason="stop")

    sleeps: list[float] = []
    provider = _groq(
        handler,
        sleep=sleeps.append,
        default_retry_wait_seconds=3.0,
    )
    result = provider.complete_with_tools(
        messages=[ConversationMessage.user("hi")], tools=_tools()
    )
    assert result.content == "ok"
    assert attempts == 2
    assert sleeps == [3.0]


def test_groq_structured_completion_uses_the_same_retry_wait() -> None:
    from pydantic import BaseModel

    class _Out(BaseModel):
        risk_summary: str

    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, text="rate limit")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"risk_summary": "ok"})}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        )

    sleeps: list[float] = []
    parsed = _groq(handler, sleep=sleeps.append).complete_structured("sys", "usr", _Out)
    assert parsed.risk_summary == "ok"
    assert attempts == 2
    assert sleeps == [1.5]


def test_groq_retry_settings_are_bounded() -> None:
    def ok(_: httpx.Request) -> httpx.Response:
        return _response({"role": "assistant", "content": "ok"}, finish_reason="stop")

    with pytest.raises(ProviderConfigError, match="max_retries must be between 0 and 3"):
        _groq(ok, max_retries=4)
    with pytest.raises(ProviderConfigError, match="must be greater than 0"):
        _groq(ok, max_retry_wait_seconds=0)
    with pytest.raises(ProviderConfigError, match="must be greater than 0"):
        _groq(ok, default_retry_wait_seconds=0)
