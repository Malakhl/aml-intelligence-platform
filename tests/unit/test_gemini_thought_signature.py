"""Mock-HTTP regression tests for Gemini thought_signature preservation."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    ToolDefinition,
)
from agents.providers.failover import FailoverLLMProvider
from agents.providers.gemini_adapter import GeminiLLMProvider, _prepare_gemini_messages
from agents.providers.groq_adapter import GroqLLMProvider
from agents.react_runtime import ReActRuntime, ReActTool
from core.exceptions import ProviderRateLimitError, ProviderRequestError, ProviderUnavailableError

GEMINI_SECRET = "gemini-secret-never-leak"
GROQ_SECRET = "gsk-secret-never-leak"
SIGNATURE_1 = "opaque-signature-alpha-001"
SIGNATURE_2 = "opaque-signature-beta-002"
_MISSING = object()


def _tool() -> ToolDefinition:
    return ToolDefinition(
        name="demo_echo",
        description="Return the provided harmless smoke-test text unchanged.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )


def _gemini(handler: Any) -> GeminiLLMProvider:
    return GeminiLLMProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=GEMINI_SECRET,
        model="gemini-test-model",
        transport=httpx.MockTransport(handler),
    )


def _groq(handler: Any) -> GroqLLMProvider:
    return GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key=GROQ_SECRET,
        model="groq-test-model",
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )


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
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        },
    )


def _raw_call(
    call_id: str = "call_signature_001",
    *,
    text: str = "hello-smoke",
    extra_content: Any = _MISSING,
) -> dict[str, Any]:
    call: dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "demo_echo",
            "arguments": json.dumps({"text": text}),
        },
    }
    if extra_content is not _MISSING:
        call["extra_content"] = extra_content
    return call


def _extra(signature: str) -> dict[str, Any]:
    return {"google": {"thought_signature": signature}}


class _FakeGroqPrimary(BaseLLMProvider):
    provider_name = "groq"
    model = "fake-groq-model"
    supports_tool_calling = True

    def __init__(self) -> None:
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def complete_structured(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise ProviderRateLimitError("simulated Groq HTTP 429")

    def complete_with_tools(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise ProviderRateLimitError("simulated Groq HTTP 429")


def test_gemini_single_tool_call_preserves_and_replays_thought_signature() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_signature_001",
                        extra_content=_extra(SIGNATURE_1),
                    )
                ]
            )
        return _response(content="final answer", finish_reason="stop")

    provider = _gemini(handler)
    messages = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
    ]
    first = provider.complete_with_tools(messages=messages, tools=[_tool()])
    assert len(first.tool_calls) == 1
    assert first.tool_calls[0].extra_content == _extra(SIGNATURE_1)

    assistant_message = first.assistant_message()
    tool_result = ConversationMessage.tool_result(
        first.tool_calls[0].id,
        json.dumps({"ok": True, "echo": "hello-smoke"}),
    )
    second = provider.complete_with_tools(
        messages=messages + [assistant_message, tool_result],
        tools=[_tool()],
    )
    assert second.content == "final answer"
    assert second.tool_calls == []

    sent_assistant = requests[1]["messages"][2]
    sent_call = sent_assistant["tool_calls"][0]
    assert sent_call["id"] == "call_signature_001"
    assert sent_call["function"]["name"] == "demo_echo"
    assert json.loads(sent_call["function"]["arguments"]) == {"text": "hello-smoke"}
    assert sent_call["extra_content"] == _extra(SIGNATURE_1)
    assert sent_call["extra_content"] is not first.tool_calls[0].extra_content
    assert first.tool_calls[0].extra_content == _extra(SIGNATURE_1)
    assert "skip_thought_signature_validator" not in json.dumps(requests[1])


def test_gemini_multiple_tool_calls_preserve_order_and_signatures() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_signature_001",
                        text="first-smoke",
                        extra_content=_extra(SIGNATURE_1),
                    ),
                    _raw_call(
                        "call_signature_002",
                        text="second-smoke",
                        extra_content=_extra(SIGNATURE_2),
                    ),
                ]
            )
        return _response(content="both done", finish_reason="stop")

    provider = _gemini(handler)
    messages = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
    ]
    first = provider.complete_with_tools(messages=messages, tools=[_tool()])
    assert [call.id for call in first.tool_calls] == [
        "call_signature_001",
        "call_signature_002",
    ]
    assert [call.extra_content for call in first.tool_calls] == [
        _extra(SIGNATURE_1),
        _extra(SIGNATURE_2),
    ]

    tool_messages = [
        ConversationMessage.tool_result(call.id, json.dumps({"ok": True, "echo": call.function.arguments["text"]}))
        for call in first.tool_calls
    ]
    second = provider.complete_with_tools(
        messages=messages + [first.assistant_message(), *tool_messages],
        tools=[_tool()],
    )
    assert second.content == "both done"

    sent_calls = requests[1]["messages"][2]["tool_calls"]
    assert [call["id"] for call in sent_calls] == [
        "call_signature_001",
        "call_signature_002",
    ]
    assert [call["extra_content"] for call in sent_calls] == [
        _extra(SIGNATURE_1),
        _extra(SIGNATURE_2),
    ]
    assert [json.loads(call["function"]["arguments"])["text"] for call in sent_calls] == [
        "first-smoke",
        "second-smoke",
    ]
    assert [msg["tool_call_id"] for msg in requests[1]["messages"][3:]] == [
        "call_signature_001",
        "call_signature_002",
    ]
    assert "skip_thought_signature_validator" not in json.dumps(requests[1])


def test_gemini_tool_call_id_normalization_preserves_signature_and_original_state() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(
                tool_calls=[
                    _raw_call("c1", extra_content=_extra(SIGNATURE_1)),
                ]
            )
        return _response(content="normalized done", finish_reason="stop")

    provider = _gemini(handler)
    messages = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
    ]
    first = provider.complete_with_tools(messages=messages, tools=[_tool()])
    assert first.tool_calls[0].id == "c1"

    assistant_message = first.assistant_message()
    tool_result = ConversationMessage.tool_result("c1", json.dumps({"ok": True}))
    second = provider.complete_with_tools(
        messages=messages + [assistant_message, tool_result],
        tools=[_tool()],
    )
    assert second.content == "normalized done"

    sent_assistant = requests[1]["messages"][2]
    sent_call = sent_assistant["tool_calls"][0]
    mapped_id = sent_call["id"]
    assert mapped_id != "c1"
    assert mapped_id.startswith("call_")
    assert requests[1]["messages"][3]["tool_call_id"] == mapped_id
    assert sent_call["extra_content"] == _extra(SIGNATURE_1)

    assert assistant_message.tool_calls is not None
    assert assistant_message.tool_calls[0].id == "c1"
    assert assistant_message.tool_calls[0].extra_content == _extra(SIGNATURE_1)
    assert tool_result.tool_call_id == "c1"


def test_gemini_parse_and_prepare_deep_copy_extra_content() -> None:
    provider = _gemini(lambda _: _response(content="unused", finish_reason="stop"))
    tool = _tool()
    raw = _raw_call("call_copy_001", extra_content=_extra(SIGNATURE_1))
    parsed = provider._parse_tool_call(raw, {tool.name: tool}, set())
    assert parsed.extra_content == _extra(SIGNATURE_1)

    raw["extra_content"]["google"]["thought_signature"] = "mutated-raw"
    assert parsed.extra_content == _extra(SIGNATURE_1)

    message = ConversationMessage.assistant(content=None, tool_calls=[parsed])
    prepared = _prepare_gemini_messages([message])
    assert prepared[0]["tool_calls"][0]["extra_content"] == _extra(SIGNATURE_1)
    assert prepared[0]["tool_calls"][0]["extra_content"] is not parsed.extra_content

    prepared[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] = "mutated-copy"
    assert parsed.extra_content == _extra(SIGNATURE_1)


def test_gemini_missing_signature_is_not_fabricated() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(tool_calls=[_raw_call("call_missing_001")])
        return _response(content="done", finish_reason="stop")

    provider = _gemini(handler)
    messages = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
    ]
    first = provider.complete_with_tools(messages=messages, tools=[_tool()])
    assert first.tool_calls[0].extra_content is None

    tool_result = ConversationMessage.tool_result("call_missing_001", json.dumps({"ok": True}))
    with pytest.raises(ProviderRequestError, match="thought_signature"):
        provider.complete_with_tools(
            messages=messages + [first.assistant_message(), tool_result],
            tools=[_tool()],
        )
    # Pre-flight validation must reject the unsigned call without making a second HTTP request.
    assert len(requests) == 1


@pytest.mark.parametrize("bad_extra_content", ["not-an-object", [], 123, None])
def test_gemini_malformed_extra_content_is_rejected(bad_extra_content: Any) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return _response(
            tool_calls=[_raw_call("call_bad_extra_001", extra_content=bad_extra_content)]
        )

    with pytest.raises(ProviderUnavailableError, match="extra_content.*JSON object") as exc_info:
        _gemini(handler).complete_with_tools(
            messages=[ConversationMessage.user("User")],
            tools=[_tool()],
        )
    assert GEMINI_SECRET not in str(exc_info.value)


def test_react_runtime_continuation_preserves_gemini_thought_signature() -> None:
    requests: list[dict[str, Any]] = []
    executed: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_react_001",
                        extra_content=_extra(SIGNATURE_1),
                    )
                ]
            )
        return _response(content="echo complete", finish_reason="stop")

    def executor(text: str) -> dict[str, Any]:
        executed.append(text)
        return {"ok": True, "echo": text}

    runtime = ReActRuntime(
        provider=_gemini(handler),
        tools=[ReActTool(definition=_tool(), executor=executor)],
        max_iterations=4,
    )
    result = runtime.run(system_prompt="System", user_message="User")
    assert result.status == "completed"
    assert result.final_answer == "echo complete"
    assert result.provider == "gemini"
    assert result.requested_provider == "gemini"
    assert result.actual_provider == "gemini"
    assert result.deterministic_fallback is False
    assert executed == ["hello-smoke"]
    assert len(requests) == 2

    second_messages = requests[1]["messages"]
    assert [msg["role"] for msg in second_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    sent_call = second_messages[2]["tool_calls"][0]
    assert sent_call["id"] == "call_react_001"
    assert sent_call["extra_content"] == _extra(SIGNATURE_1)
    assert sent_call["function"]["name"] == "demo_echo"
    assert json.loads(sent_call["function"]["arguments"]) == {"text": "hello-smoke"}
    assert second_messages[3]["tool_call_id"] == "call_react_001"
    assert json.loads(second_messages[3]["content"]) == {"ok": True, "echo": "hello-smoke"}


def test_failover_continuation_preserves_gemini_thought_signature() -> None:
    requests: list[dict[str, Any]] = []

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_failover_001",
                        extra_content=_extra(SIGNATURE_1),
                    )
                ]
            )
        return _response(content="failover done", finish_reason="stop")

    fake_primary = _FakeGroqPrimary()
    chain = FailoverLLMProvider(
        primary=fake_primary,
        secondary=_gemini(gemini_handler),
    )
    messages = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
    ]
    first = chain.complete_with_tools(messages=messages, tools=[_tool()])
    assert first.metadata.provider == "gemini"
    assert first.metadata.requested_provider == "groq"
    assert first.metadata.actual_provider == "gemini"
    assert first.tool_calls[0].extra_content == _extra(SIGNATURE_1)
    assert fake_primary.calls == 1

    tool_result = ConversationMessage.tool_result(
        first.tool_calls[0].id,
        json.dumps({"ok": True, "echo": "hello-smoke"}),
    )
    second = chain.complete_with_tools(
        messages=messages + [first.assistant_message(), tool_result],
        tools=[_tool()],
    )
    assert second.content == "failover done"
    assert second.metadata.provider == "gemini"
    assert second.metadata.requested_provider == "groq"
    assert second.metadata.actual_provider == "gemini"
    assert fake_primary.calls == 1

    sent_call = requests[1]["messages"][2]["tool_calls"][0]
    assert sent_call["id"] == "call_failover_001"
    assert sent_call["extra_content"] == _extra(SIGNATURE_1)


def test_groq_requests_remain_unchanged_without_extra_content() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests.append(body)
        if len(requests) == 1:
            return _response(tool_calls=[_raw_call("call_groq_001")])
        return _response(content="groq done", finish_reason="stop")

    provider = _groq(handler)
    messages = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
    ]
    first = provider.complete_with_tools(messages=messages, tools=[_tool()])
    assert first.tool_calls[0].extra_content is None
    assert requests[0]["messages"] == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "User"},
    ]
    assert "extra_content" not in json.dumps(requests[0])

    tool_result = ConversationMessage.tool_result(
        first.tool_calls[0].id,
        json.dumps({"ok": True, "echo": "hello-smoke"}),
    )
    second = provider.complete_with_tools(
        messages=messages + [first.assistant_message(), tool_result],
        tools=[_tool()],
    )
    assert second.content == "groq done"
    assert "extra_content" not in json.dumps(requests[1])
    sent_call = requests[1]["messages"][2]["tool_calls"][0]
    assert set(sent_call) == {"id", "type", "function"}
    assert set(sent_call["function"]) == {"name", "arguments"}


def test_gemini_parallel_tool_calls_accept_first_call_signature_only() -> None:
    """Live gemini-3.5-flash-lite attaches thought_signature only to the first parallel call."""
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        if len(requests) == 1:
            return _response(
                tool_calls=[
                    _raw_call(
                        "call_parallel_first_001",
                        text="alpha-smoke",
                        extra_content=_extra(SIGNATURE_1),
                    ),
                    _raw_call(
                        "call_parallel_second_002",
                        text="beta-smoke",
                    ),
                ]
            )
        return _response(content="parallel done", finish_reason="stop")

    provider = _gemini(handler)
    messages = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
    ]
    first = provider.complete_with_tools(messages=messages, tools=[_tool()])
    assert [call.id for call in first.tool_calls] == [
        "call_parallel_first_001",
        "call_parallel_second_002",
    ]
    assert first.tool_calls[0].extra_content == _extra(SIGNATURE_1)
    assert first.tool_calls[1].extra_content is None

    tool_messages = [
        ConversationMessage.tool_result(
            call.id,
            json.dumps({"ok": True, "echo": call.function.arguments["text"]}),
        )
        for call in first.tool_calls
    ]
    second = provider.complete_with_tools(
        messages=messages + [first.assistant_message(), *tool_messages],
        tools=[_tool()],
    )
    assert second.content == "parallel done"
    assert len(requests) == 2

    sent_calls = requests[1]["messages"][2]["tool_calls"]
    assert [call["id"] for call in sent_calls] == [
        "call_parallel_first_001",
        "call_parallel_second_002",
    ]
    assert sent_calls[0]["extra_content"] == _extra(SIGNATURE_1)
    assert "extra_content" not in sent_calls[1]
    assert [json.loads(call["function"]["arguments"])["text"] for call in sent_calls] == [
        "alpha-smoke",
        "beta-smoke",
    ]
    assert [msg["tool_call_id"] for msg in requests[1]["messages"][3:]] == [
        "call_parallel_first_001",
        "call_parallel_second_002",
    ]
    assert "skip_thought_signature_validator" not in json.dumps(requests[1])


@pytest.mark.parametrize(
    "bad_extra_content",
    [
        _MISSING,
        {},
        {"google": {}},
        {"google": {"thought_signature": ""}},
        {"google": {"thought_signature": "   "}},
        {"google": {"thought_signature": 123}},
        {"other": {"thought_signature": SIGNATURE_1}},
    ],
)
def test_gemini_parallel_invalid_first_call_rejected_before_http(
    bad_extra_content: Any,
) -> None:
    """Even if the second call is signed, an unsigned/invalid first call must be rejected."""
    http_calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return _response(content="should never be called", finish_reason="stop")

    first_call: dict[str, Any] = {
        "id": "call_parallel_bad_first_001",
        "type": "function",
        "function": {"name": "demo_echo", "arguments": {"text": "alpha"}},
    }
    if bad_extra_content is not _MISSING:
        first_call["extra_content"] = bad_extra_content

    second_call: dict[str, Any] = {
        "id": "call_parallel_signed_second_002",
        "type": "function",
        "function": {"name": "demo_echo", "arguments": {"text": "beta"}},
        "extra_content": _extra(SIGNATURE_2),
    }

    history = [
        ConversationMessage.system("System"),
        ConversationMessage.user("User"),
        ConversationMessage.assistant(content=None, tool_calls=[first_call, second_call]),
        ConversationMessage.tool_result("call_parallel_bad_first_001", json.dumps({"ok": True})),
        ConversationMessage.tool_result("call_parallel_signed_second_002", json.dumps({"ok": True})),
    ]

    with pytest.raises(ProviderRequestError, match="first tool call.*thought_signature"):
        _gemini(handler).complete_with_tools(messages=history, tools=[_tool()])

    assert http_calls == 0
