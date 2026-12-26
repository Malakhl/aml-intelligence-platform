"""Gemini quota guard and 429 parsing: fake clock, no network, no real waiting."""

from __future__ import annotations

import threading

import httpx
import pytest

from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.providers.gemini_quota import (
    GeminiQuotaGuard,
    get_shared_gemini_quota_guard,
    reset_shared_gemini_quota_guards,
)
from core.exceptions import ProviderRateLimitError


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _guard(clock: _Clock, **overrides: float) -> GeminiQuotaGuard:
    values: dict[str, float] = {
        "max_requests_per_minute": 2,
        "max_requests_per_day": 100,
        "max_wait_seconds": 60.0,
    }
    values.update(overrides)
    return GeminiQuotaGuard(clock=clock, sleep=clock.sleep, **values)  # type: ignore[arg-type]


def _use(guard: GeminiQuotaGuard) -> None:
    with guard.request_slot():
        pass


def test_per_minute_limit_waits_only_as_long_as_needed() -> None:
    clock = _Clock()
    guard = _guard(clock)
    _use(guard)
    clock.now += 20
    _use(guard)
    _use(guard)
    assert clock.sleeps == [40.0]


def test_per_minute_limit_gives_up_when_the_wait_is_too_long() -> None:
    clock = _Clock()
    guard = _guard(clock, max_wait_seconds=5.0)
    _use(guard)
    _use(guard)
    with pytest.raises(ProviderRateLimitError) as excinfo:
        _use(guard)
    assert excinfo.value.quota_scope == "minute"
    assert clock.sleeps == []


def test_daily_budget_blocks_without_waiting_and_recovers() -> None:
    clock = _Clock()
    guard = _guard(clock, max_requests_per_minute=10, max_requests_per_day=2)
    _use(guard)
    _use(guard)
    with pytest.raises(ProviderRateLimitError) as excinfo:
        _use(guard)
    assert excinfo.value.quota_scope == "day"
    assert clock.sleeps == []
    clock.now += 86_400
    _use(guard)


@pytest.mark.parametrize(
    ("retry_after", "scope", "blocked_for"),
    [(7.0, "minute", 7.0), (None, "unknown", 60.0), (7.0, "day", 3600.0)],
)
def test_provider_429_starts_a_bounded_cooldown(
    retry_after: float | None, scope: str, blocked_for: float
) -> None:
    clock = _Clock()
    guard = _guard(clock)
    guard.record_rate_limit(
        ProviderRateLimitError("x", retry_after_seconds=retry_after, quota_scope=scope)  # type: ignore[arg-type]
    )
    clock.now += blocked_for - 1
    with pytest.raises(ProviderRateLimitError, match="cooldown"):
        _use(guard)
    clock.now += 1
    _use(guard)


def test_slot_is_released_after_an_error_and_precheck_uses_no_quota() -> None:
    clock = _Clock()
    guard = _guard(clock, max_requests_per_minute=1, max_wait_seconds=0.0)

    def refuse() -> None:
        raise RuntimeError("stopped")

    for _ in range(3):
        with pytest.raises(RuntimeError):
            with guard.request_slot(precheck=refuse):
                raise AssertionError("must not run")
    _use(guard)


def test_concurrency_limit_serializes_requests() -> None:
    guard = GeminiQuotaGuard(max_requests_per_minute=100, max_requests_per_day=100)
    lock = threading.Lock()
    active = 0
    peak = 0

    def work() -> None:
        nonlocal active, peak
        with guard.request_slot():
            with lock:
                active += 1
                peak = max(peak, active)
            threading.Event().wait(0.02)
            with lock:
                active -= 1

    threads = [threading.Thread(target=work) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert peak == 1


def test_shared_guard_is_reused_per_key_and_does_not_store_the_key() -> None:
    import agents.providers.gemini_quota as quota

    reset_shared_gemini_quota_guards()
    limits = dict(
        max_requests_per_minute=1, max_requests_per_day=1, max_concurrency=1, max_wait_seconds=1.0
    )
    first = get_shared_gemini_quota_guard(api_key="secret-a", model="m", **limits)  # type: ignore[arg-type]
    assert get_shared_gemini_quota_guard(api_key="secret-a", model="m", **limits) is first  # type: ignore[arg-type]
    assert get_shared_gemini_quota_guard(api_key="secret-b", model="m", **limits) is not first  # type: ignore[arg-type]
    assert "secret-a" not in repr(quota._guards)
    reset_shared_gemini_quota_guards()


@pytest.mark.parametrize(
    ("headers", "body", "retry_after", "scope"),
    [
        ({"Retry-After": "7"}, "quota", 7.0, "unknown"),
        ({}, '{"quotaId":"GenerateRequestsPerMinutePerProject","retryDelay": "12.5s"}', 12.5, "minute"),
        ({}, '{"quotaId":"GenerateRequestsPerDayPerProjectPerModel"}', None, "day"),
        ({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, "", None, "unknown"),
    ],
)
def test_adapter_reads_retry_delay_and_quota_scope(
    headers: dict[str, str], body: str, retry_after: float | None, scope: str
) -> None:
    provider = GeminiLLMProvider(
        "https://mock.invalid",
        "key",
        "model",
        transport=httpx.MockTransport(lambda _: httpx.Response(429, headers=headers, text=body)),
    )
    with pytest.raises(ProviderRateLimitError) as excinfo:
        provider._post_chat_completions({})
    assert excinfo.value.retry_after_seconds == retry_after
    assert excinfo.value.quota_scope == scope
