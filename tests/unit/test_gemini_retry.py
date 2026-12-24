"""One retry on HTTP 503 and on nothing else: mocked transport, fake clock, no network."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from agents.providers.base import ConversationMessage, ToolDefinition
from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.providers.gemini_primary import GeminiPrimaryProvider
from agents.providers.gemini_quota import GeminiQuotaGuard
from core.exceptions import ProviderUnavailableError


class _Out(BaseModel):
    text: str


Step = int | type[httpx.TransportError]


class _Harness:
    """Provider whose transport plays `steps` in order; extra requests fail the test."""

    def __init__(self, *steps: Step, **limits: int) -> None:
        self.steps = list(steps)
        self.bodies: list[bytes] = []
        self.sleeps: list[float] = []
        self.now = 1000.0
        self.guard = GeminiQuotaGuard(
            max_requests_per_minute=limits.get("rpm", 100),
            max_requests_per_day=limits.get("rpd", 100),
            clock=lambda: self.now,
            sleep=self._sleep,
        )
        self.provider = GeminiPrimaryProvider(
            gemini=GeminiLLMProvider(
                base_url="https://gemini.invalid/v1",
                api_key="test-key",
                model="gemini-test-model",
                transport=httpx.MockTransport(self._handle),
            ),
            quota_guard=self.guard,
        )

    def _sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(request.content)
        step = self.steps.pop(0)
        if not isinstance(step, int):
            raise step("mocked", request=request)
        if step != 200:
            return httpx.Response(step, text="mocked error")
        message = {"role": "assistant", "content": json.dumps({"text": "from gemini"})}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    def ask(self) -> Any:
        return self.provider.complete_structured_with_metadata(
            "sys", "usr", _Out, {"text": "from rules"}
        )


def test_503_then_200_succeeds_after_one_identical_retry() -> None:
    h = _Harness(503, 200)
    result = h.ask()
    assert result.content == {"text": "from gemini"}
    assert not result.deterministic_fallback
    assert len(h.bodies) == 2
    assert h.bodies[0] == h.bodies[1]
    assert h.sleeps == [1.0]


def test_503_twice_falls_back_and_stops_calling_gemini() -> None:
    h = _Harness(503, 503)
    first, second = h.ask(), h.ask()
    assert len(h.bodies) == 2
    assert h.sleeps == [1.0]
    for result in (first, second):
        assert result.content == {"text": "from rules"}
        assert result.deterministic_fallback is True
        assert result.actual_provider == "deterministic"


@pytest.mark.parametrize(
    "step",
    [400, 401, 403, 404, 413, 422, 429, 500, 502, 504, httpx.ReadTimeout, httpx.ConnectError],
)
def test_every_other_failure_is_attempted_once(step: Step) -> None:
    h = _Harness(step)
    assert h.ask().deterministic_fallback is True
    assert len(h.bodies) == 1
    assert h.sleeps == []


@pytest.mark.parametrize("second", [401, 429, 500, httpx.ReadTimeout])
def test_a_retry_that_fails_differently_is_not_retried_again(second: Step) -> None:
    h = _Harness(503, second)
    assert h.ask().deterministic_fallback is True
    assert len(h.bodies) == 2


@pytest.mark.parametrize("limits", [{"rpd": 1}, {"rpm": 1}])
def test_retry_never_exceeds_the_local_budget(limits: dict[str, int]) -> None:
    h = _Harness(503, **limits)
    result = h.ask()
    assert len(h.bodies) == 1
    assert h.sleeps == [1.0]
    assert "ProviderUnavailableError" in result.fallback_reason


def test_retry_is_counted_in_the_local_budget() -> None:
    h = _Harness(503, 200, rpd=2)
    assert not h.ask().deterministic_fallback
    assert h.ask().deterministic_fallback is True
    assert len(h.bodies) == 2


def test_tool_calls_use_the_same_single_retry() -> None:
    tool = ToolDefinition(name="lookup", description="d", parameters={"type": "object"})
    messages = [ConversationMessage(role="user", content="hi")]

    def ask(h: _Harness) -> Callable[[], Any]:
        return lambda: h.provider.complete_with_tools(messages, [tool])

    recovered = _Harness(503, 200)
    assert ask(recovered)().content == json.dumps({"text": "from gemini"})
    assert len(recovered.bodies) == 2

    failed = _Harness(503, 503)
    with pytest.raises(ProviderUnavailableError):
        ask(failed)()
    assert len(failed.bodies) == 2
