"""Process-wide Gemini request pacing and quota-exhaustion memory.

One guard is shared by every investigation that uses the same API key and model in
this Python process. It limits concurrency, requests per minute, and requests per
rolling 24 hours, and it remembers an HTTP 429 so other investigations do not keep
calling an exhausted provider.

State is in memory only: it resets on restart and is not shared between processes.
The rolling 24-hour window is stricter than a fixed daily reset.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

from core.exceptions import ProviderRateLimitError

QuotaScope = Literal["minute", "day", "unknown"]

_MINUTE_SECONDS = 60.0
_DAY_SECONDS = 86_400.0


class GeminiQuotaGuard:
    """Thread-safe limiter and cooldown tracker for one Gemini API key and model."""

    def __init__(
        self,
        *,
        max_requests_per_minute: int,
        max_requests_per_day: int,
        max_concurrency: int = 1,
        max_wait_seconds: float = 60.0,
        default_cooldown_seconds: float = 60.0,
        daily_cooldown_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._rpm = int(max_requests_per_minute)
        self._rpd = int(max_requests_per_day)
        self._max_wait = float(max_wait_seconds)
        self._default_cooldown = float(default_cooldown_seconds)
        self._daily_cooldown = float(daily_cooldown_seconds)
        self._clock = clock
        self._sleep = sleep
        self._slots = threading.BoundedSemaphore(int(max_concurrency))
        self._lock = threading.Lock()
        self._requests: deque[float] = deque()
        self._blocked_until = 0.0
        self._blocked_scope: QuotaScope = "unknown"

    def _reserve_or_wait_time(self) -> float:
        """Record one request and return 0, or return the seconds until one is allowed."""
        with self._lock:
            now = self._clock()
            if now < self._blocked_until:
                raise ProviderRateLimitError(
                    "Gemini request skipped: quota cooldown is active.",
                    retry_after_seconds=self._blocked_until - now,
                    quota_scope=self._blocked_scope,
                )
            while self._requests and now - self._requests[0] >= _DAY_SECONDS:
                self._requests.popleft()
            if len(self._requests) >= self._rpd:
                raise ProviderRateLimitError(
                    "Gemini request skipped: local daily request budget is used up.",
                    retry_after_seconds=_DAY_SECONDS - (now - self._requests[0]),
                    quota_scope="day",
                )
            if len(self._requests) >= self._rpm:
                wait = _MINUTE_SECONDS - (now - self._requests[-self._rpm])
                if wait > 0:
                    return wait
            self._requests.append(now)
            return 0.0

    @contextmanager
    def request_slot(self, precheck: Callable[[], None] | None = None) -> Iterator[None]:
        """Hold one concurrency slot for one HTTP request, waiting at most `max_wait_seconds`.

        `precheck` runs after the slot is acquired, so a caller that queued behind a failing
        request can give up without using quota.
        """
        deadline = self._clock() + self._max_wait
        if not self._slots.acquire(timeout=self._max_wait):
            raise ProviderRateLimitError(
                "Gemini request skipped: no concurrency slot became free in time.",
                quota_scope="minute",
            )
        try:
            while True:
                if precheck is not None:
                    precheck()
                wait = self._reserve_or_wait_time()
                if wait <= 0:
                    break
                if self._clock() + wait > deadline:
                    raise ProviderRateLimitError(
                        "Gemini request skipped: local per-minute request budget is used up.",
                        retry_after_seconds=wait,
                        quota_scope="minute",
                    )
                self._sleep(wait)
            yield
        finally:
            self._slots.release()

    def wait_and_reserve_retry(self, delay_seconds: float) -> bool:
        """Sleep, then count one more request for a caller that already holds a slot.

        Returns False instead of waiting longer when the local budget does not allow it now.
        """
        self._sleep(delay_seconds)
        try:
            return self._reserve_or_wait_time() <= 0
        except ProviderRateLimitError:
            return False

    def record_rate_limit(self, error: ProviderRateLimitError) -> None:
        """Start a cooldown after Gemini itself returned HTTP 429."""
        scope: QuotaScope = error.quota_scope or "unknown"
        cooldown = error.retry_after_seconds or self._default_cooldown
        if scope == "day":
            cooldown = max(cooldown, self._daily_cooldown)
        with self._lock:
            until = self._clock() + cooldown
            if until > self._blocked_until:
                self._blocked_until = until
                self._blocked_scope = scope


_guards: dict[tuple[object, ...], GeminiQuotaGuard] = {}
_guards_lock = threading.Lock()


def get_shared_gemini_quota_guard(
    *,
    api_key: str,
    model: str,
    max_requests_per_minute: int,
    max_requests_per_day: int,
    max_concurrency: int,
    max_wait_seconds: float,
) -> GeminiQuotaGuard:
    """Return the process-wide guard for this key, model, and limits (the key is only hashed)."""
    key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_key = (
        key_digest,
        model,
        max_requests_per_minute,
        max_requests_per_day,
        max_concurrency,
        max_wait_seconds,
    )
    with _guards_lock:
        guard = _guards.get(cache_key)
        if guard is None:
            guard = GeminiQuotaGuard(
                max_requests_per_minute=max_requests_per_minute,
                max_requests_per_day=max_requests_per_day,
                max_concurrency=max_concurrency,
                max_wait_seconds=max_wait_seconds,
            )
            _guards[cache_key] = guard
        return guard


def reset_shared_gemini_quota_guards() -> None:
    """Forget all shared guards (test isolation only)."""
    with _guards_lock:
        _guards.clear()
