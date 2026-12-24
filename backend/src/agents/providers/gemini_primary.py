"""Gemini as the only external provider, with deterministic fallback for every failure.

Structured completions fall back to the caller's deterministic payload. Tool-calling
completions raise `ProviderUnavailableError`, because the ReAct agents own that fallback.

A provider instance belongs to one workflow. After a transport, quota, or request error
it stops calling Gemini for the rest of that workflow. A malformed model answer affects
only the call that produced it.

An HTTP 503 is retried once after a short wait. No other failure is retried.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    LLMCompletionResult,
    ToolChoice,
    ToolCompletionResult,
    ToolDefinition,
)
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.gemini_quota import GeminiQuotaGuard
from core.exceptions import (
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from core.logging import get_logger

TModel = TypeVar("TModel", bound=BaseModel)
TResult = TypeVar("TResult")

logger = get_logger(__name__)

_RETRY_STATUS = 503
_RETRY_DELAY_SECONDS = 1.0


class GeminiPrimaryProvider(BaseLLMProvider):
    """Gemini -> deterministic provider with quota protection and no other LLM vendor."""

    def __init__(self, *, gemini: BaseLLMProvider, quota_guard: GeminiQuotaGuard) -> None:
        self._gemini = gemini
        self._quota = quota_guard
        self._deterministic = DeterministicLLMProvider()
        self.provider_name = gemini.provider_name
        self.model = gemini.model
        self.supports_tool_calling = gemini.supports_tool_calling
        # Only ever goes from None to a reason, so parallel nodes can share it safely.
        self._stopped_by: str | None = None

    @property
    def requested_provider_name(self) -> str:
        return self.provider_name

    def is_available(self) -> bool:
        """Report configuration only; an exhausted quota is handled by fallback."""
        return self._gemini.is_available()

    def _raise_if_stopped(self) -> None:
        if self._stopped_by is not None:
            raise ProviderUnavailableError(
                f"Gemini was not called: it already failed in this workflow ({self._stopped_by})."
            )

    def _request_with_one_retry(self, request: Callable[[], TResult]) -> TResult:
        """Send the request, repeating it once if Gemini answers HTTP 503.

        The caller's slot is held while waiting, so queued calls do not reach a busy provider.
        """
        try:
            return request()
        except ProviderUnavailableError as exc:
            if exc.status_code != _RETRY_STATUS:
                raise
            if not self._quota.wait_and_reserve_retry(_RETRY_DELAY_SECONDS):
                raise
            logger.warning(
                "Gemini retry",
                extra={"extra_fields": {"event": "gemini_retry", "status_code": _RETRY_STATUS}},
            )
        return request()

    def _call_gemini(self, request: Callable[[], TResult]) -> TResult:
        """Run one paced Gemini request and remember failures that would repeat."""
        self._raise_if_stopped()
        try:
            with self._quota.request_slot(precheck=self._raise_if_stopped):
                try:
                    return self._request_with_one_retry(request)
                except ProviderRateLimitError as exc:
                    # Recorded before the slot is released, so queued callers see it.
                    self._quota.record_rate_limit(exc)
                    self._stopped_by = type(exc).__name__
                    raise
                except ProviderConfigError as exc:
                    if not getattr(exc, "malformed_response", False):
                        self._stopped_by = type(exc).__name__
                    raise
        except ProviderRateLimitError as exc:
            self._stopped_by = self._stopped_by or type(exc).__name__
            raise

    def _failure_reason(self, exc: ProviderConfigError) -> str:
        """Describe a failure by class and quota scope only; provider text is never copied."""
        reason = f"gemini failed ({self._stopped_by or type(exc).__name__}"
        if isinstance(exc, ProviderRateLimitError) and exc.quota_scope:
            reason += f", quota scope: {exc.quota_scope}"
        return reason + ")"

    def _log_fallback(self, exc: ProviderConfigError, target: str) -> None:
        logger.log(
            logging.WARNING,
            "Gemini fallback",
            extra={
                "extra_fields": {
                    "event": "gemini_deterministic_fallback",
                    "requested_provider": self.provider_name,
                    "actual_provider": target,
                    "error_class": self._stopped_by or type(exc).__name__,
                }
            },
        )

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> TModel:
        envelope = self.complete_structured_with_metadata(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            context_payload=context_payload,
        )
        return response_model.model_validate(envelope.content)

    def complete_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        try:
            return self._call_gemini(
                lambda: self._gemini.complete_structured_with_metadata(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                )
            )
        except ProviderConfigError as exc:
            reason = self._failure_reason(exc)
            if context_payload is None:
                raise ProviderUnavailableError(
                    f"{reason}; no deterministic payload was supplied for fallback."
                ) from exc
            self._log_fallback(exc, "deterministic")
        result = self._deterministic.complete_structured_with_metadata(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            context_payload=context_payload,
        )
        return result.model_copy(
            update={
                "requested_provider": self.provider_name,
                "actual_provider": "deterministic",
                "deterministic_fallback": True,
                "fallback_reason": f"{reason}; deterministic fallback used",
            }
        )

    def complete_with_tools(
        self,
        messages: Sequence[ConversationMessage | Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]],
        tool_choice: str | ToolChoice | Mapping[str, Any] | None = None,
    ) -> ToolCompletionResult:
        try:
            return self._call_gemini(
                lambda: self._gemini.complete_with_tools(
                    messages=messages, tools=tools, tool_choice=tool_choice
                )
            )
        except ProviderConfigError as exc:
            self._log_fallback(exc, "deterministic_agent_fallback")
            raise ProviderUnavailableError(
                f"{self._failure_reason(exc)}; deterministic fallback must be handled by the agent."
            ) from exc
