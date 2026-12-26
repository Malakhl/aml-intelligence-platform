"""Provider failover chain: Groq primary -> Gemini on HTTP 429 -> deterministic.

The wrapper implements the existing BaseLLMProvider contract. It never executes
tools and never modifies the conversation state passed by the ReAct runtime.
Failover to Gemini happens only after a primary HTTP 429 rate-limit/quota error.
Once switched, the chain stays on Gemini for the remaining calls of the same
investigation instance. A new investigation builds a new chain and tries the
primary provider first again.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    LLMCompletionMetadata,
    LLMCompletionResult,
    ToolChoice,
    ToolCompletionResult,
    ToolDefinition,
)
from agents.providers.deterministic import DeterministicLLMProvider
from core.exceptions import (
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderUnavailableError,
)
from core.logging import get_logger

TModel = TypeVar("TModel", bound=BaseModel)

logger = get_logger(__name__)


def _history_has_assistant_tool_calls(
    messages: Sequence[ConversationMessage | Mapping[str, Any]],
) -> bool:
    """Return True when history already contains assistant tool calls from a prior turn."""
    for item in messages:
        if isinstance(item, ConversationMessage):
            if item.role == "assistant" and item.tool_calls:
                return True
        elif isinstance(item, Mapping):
            if item.get("role") == "assistant" and item.get("tool_calls"):
                return True
    return False


class FailoverLLMProvider(BaseLLMProvider):
    """Sticky Groq -> Gemini -> deterministic provider chain."""

    def __init__(
        self,
        *,
        primary: BaseLLMProvider,
        secondary: BaseLLMProvider | None = None,
        deterministic: BaseLLMProvider | None = None,
    ) -> None:
        if primary.provider_name == "deterministic":
            raise ProviderConfigError(
                "FailoverLLMProvider requires a non-deterministic primary provider."
            )
        self.primary = primary
        self.secondary = secondary
        self.deterministic = deterministic or DeterministicLLMProvider()
        self.provider_name = primary.provider_name
        self.model = primary.model
        self.supports_tool_calling = bool(
            primary.supports_tool_calling
            or (secondary is not None and secondary.supports_tool_calling)
        )
        self._secondary_active = False
        self._switch_blocked_by_history = False
        self._primary_error_class: str | None = None
        self._secondary_error_class: str | None = None

    @property
    def requested_provider_name(self) -> str:
        return self.primary.provider_name

    def is_available(self) -> bool:
        try:
            if self.primary.is_available():
                return True
        except Exception:
            pass
        if self.secondary is not None:
            try:
                return bool(self.secondary.is_available())
            except Exception:
                return False
        return False

    def _log_provider_event(
        self,
        event: str,
        *,
        from_provider: str | None,
        to_provider: str,
        error_class: str | None = None,
        reason: str | None = None,
        level: int = logging.WARNING,
    ) -> None:
        """Emit safe structured telemetry: no keys, prompts, tool args, or transaction data."""
        fields: dict[str, Any] = {
            "event": event,
            "requested_provider": self.provider_name,
            "actual_provider": to_provider,
            "to_provider": to_provider,
        }
        if from_provider is not None:
            fields["from_provider"] = from_provider
        if error_class is not None:
            fields["error_class"] = error_class
        if reason is not None:
            fields["reason"] = reason
        logger.log(
            level,
            "LLM provider failover event",
            extra={"extra_fields": fields},
        )

    def _activate_secondary(self, primary_exc: ProviderRateLimitError) -> None:
        self._secondary_active = True
        self._primary_error_class = type(primary_exc).__name__
        target = (
            self.secondary.provider_name
            if self.secondary is not None
            else "deterministic_fallback"
        )
        self._log_provider_event(
            "llm_provider_switch",
            from_provider=self.primary.provider_name,
            to_provider=target,
            error_class=self._primary_error_class,
            reason="http_429_rate_limit",
        )

    def _failure_summary(self, secondary_exc: BaseException | None = None) -> str:
        primary = self.primary.provider_name
        secondary_name = (
            self.secondary.provider_name if self.secondary is not None else "Gemini"
        )
        primary_error = self._primary_error_class or "ProviderRateLimitError"
        if self.secondary is None:
            return (
                f"{primary} HTTP 429 rate limit ({primary_error}); "
                f"{secondary_name} secondary provider is not configured"
            )
        if secondary_exc is not None:
            return (
                f"{primary} HTTP 429 rate limit ({primary_error}); "
                f"{secondary_name} fallback failed ({type(secondary_exc).__name__})"
            )
        return (
            f"{primary} HTTP 429 rate limit ({primary_error}); "
            f"{secondary_name} fallback also rate limited or unavailable"
        )

    def _structured_deterministic_fallback(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None,
        failure_summary: str,
        cause: BaseException | None,
    ) -> LLMCompletionResult:
        if context_payload is None:
            error = ProviderUnavailableError(
                f"{failure_summary}; deterministic fallback is unavailable because "
                "no deterministic context_payload was supplied."
            )
            if cause is not None:
                raise error from cause
            raise error
        self._log_provider_event(
            "llm_provider_fallback",
            from_provider=self.secondary.provider_name if self.secondary is not None else None,
            to_provider="deterministic",
            error_class=self._secondary_error_class or self._primary_error_class,
            reason="structured_deterministic_fallback",
        )
        fallback_reason = f"{failure_summary}; deterministic fallback used"
        try:
            result = self.deterministic.complete_structured_with_metadata(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                context_payload=context_payload,
            )
        except Exception as exc:
            error = ProviderConfigError(
                f"{failure_summary}; deterministic fallback failed: "
                f"{type(exc).__name__}: {exc}"
            )
            if cause is not None:
                raise error from cause
            raise error from exc
        return result.model_copy(
            update={
                "provider": "deterministic",
                "model": "deterministic",
                "requested_provider": self.provider_name,
                "actual_provider": "deterministic",
                "deterministic_fallback": True,
                "fallback_reason": fallback_reason,
            }
        )

    def _structured_via_secondary(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None,
        cause: BaseException | None,
    ) -> LLMCompletionResult:
        if self.secondary is None:
            return self._structured_deterministic_fallback(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                context_payload=context_payload,
                failure_summary=self._failure_summary(),
                cause=cause,
            )
        try:
            result = self.secondary.complete_structured_with_metadata(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                context_payload=context_payload,
            )
        except ProviderRequestError as exc:
            self._log_provider_event(
                "llm_provider_secondary_request_error",
                from_provider=self.secondary.provider_name,
                to_provider=self.secondary.provider_name,
                error_class=type(exc).__name__,
                reason="secondary_invalid_request_no_switch",
            )
            raise
        except (ProviderRateLimitError, ProviderUnavailableError) as exc:
            self._secondary_error_class = type(exc).__name__
            return self._structured_deterministic_fallback(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                context_payload=context_payload,
                failure_summary=self._failure_summary(exc),
                cause=exc,
            )
        return result.model_copy(
            update={
                "requested_provider": self.provider_name,
                "actual_provider": result.provider,
                "deterministic_fallback": False,
                "fallback_reason": None,
            }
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
        if self._secondary_active:
            return self._structured_via_secondary(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                context_payload=context_payload,
                cause=None,
            )
        try:
            result = self.primary.complete_structured_with_metadata(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                context_payload=context_payload,
            )
        except ProviderRateLimitError as exc:
            self._activate_secondary(exc)
            return self._structured_via_secondary(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                context_payload=context_payload,
                cause=exc,
            )
        return result.model_copy(
            update={
                "requested_provider": self.provider_name,
                "actual_provider": result.provider,
                "deterministic_fallback": False,
                "fallback_reason": None,
            }
        )

    def _tag_tool_result(self, result: ToolCompletionResult) -> ToolCompletionResult:
        metadata: LLMCompletionMetadata = result.metadata.model_copy(
            update={
                "requested_provider": self.provider_name,
                "actual_provider": result.metadata.provider,
                "deterministic_fallback": False,
                "fallback_reason": None,
            }
        )
        return result.model_copy(update={"metadata": metadata})

    def _tools_via_secondary(
        self,
        *,
        messages: Sequence[ConversationMessage | Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]],
        tool_choice: str | ToolChoice | Mapping[str, Any] | None,
        cause: BaseException | None,
    ) -> ToolCompletionResult:
        if self.secondary is None:
            self._log_provider_event(
                "llm_provider_fallback_unavailable",
                from_provider=self.primary.provider_name,
                to_provider="deterministic_agent_fallback",
                error_class=self._primary_error_class,
                reason="secondary_not_configured_for_tools",
            )
            error = ProviderUnavailableError(
                f"{self._failure_summary()}; deterministic tool-calling fallback "
                "must be handled by the agent."
            )
            if cause is not None:
                raise error from cause
            raise error
        try:
            result = self.secondary.complete_with_tools(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
            )
        except ProviderRequestError as exc:
            self._log_provider_event(
                "llm_provider_secondary_request_error",
                from_provider=self.secondary.provider_name,
                to_provider=self.secondary.provider_name,
                error_class=type(exc).__name__,
                reason="secondary_invalid_request_no_switch",
            )
            raise
        except (ProviderRateLimitError, ProviderUnavailableError) as exc:
            self._secondary_error_class = type(exc).__name__
            self._log_provider_event(
                "llm_provider_fallback_unavailable",
                from_provider=self.secondary.provider_name,
                to_provider="deterministic_agent_fallback",
                error_class=self._secondary_error_class,
                reason="secondary_tool_call_failed",
            )
            raise ProviderUnavailableError(
                f"{self._failure_summary(exc)}; deterministic tool-calling fallback "
                "must be handled by the agent."
            ) from exc
        return self._tag_tool_result(result)

    def _block_unsafe_tool_switch(self, cause: BaseException | None) -> ToolCompletionResult:
        secondary_name = (
            self.secondary.provider_name if self.secondary is not None else "secondary"
        )
        self._switch_blocked_by_history = True
        self._log_provider_event(
            "llm_provider_fallback_unavailable",
            from_provider=self.primary.provider_name,
            to_provider="deterministic_agent_fallback",
            error_class=self._primary_error_class,
            reason="unsigned_history_incompatible_with_secondary",
        )
        error = ProviderUnavailableError(
            f"{self._failure_summary()}; unsafe mid-investigation switch blocked because "
            f"unsigned assistant tool-call history is incompatible with {secondary_name} "
            "(missing thought_signature); deterministic tool-calling fallback must be "
            "handled by the agent."
        )
        if cause is not None:
            raise error from cause
        raise error

    def complete_with_tools(
        self,
        messages: Sequence[ConversationMessage | Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]],
        tool_choice: str | ToolChoice | Mapping[str, Any] | None = None,
    ) -> ToolCompletionResult:
        if self._switch_blocked_by_history:
            return self._block_unsafe_tool_switch(cause=None)
        if self._secondary_active:
            return self._tools_via_secondary(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                cause=None,
            )
        try:
            result = self.primary.complete_with_tools(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
            )
        except ProviderRateLimitError as exc:
            self._activate_secondary(exc)
            if self.secondary is not None and _history_has_assistant_tool_calls(messages):
                return self._block_unsafe_tool_switch(cause=exc)
            return self._tools_via_secondary(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                cause=exc,
            )
        return self._tag_tool_result(result)
