"""Abstract base protocol and response contract for LLM providers."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from core.exceptions import ProviderConfigError

TModel = TypeVar("TModel", bound=BaseModel)


def validate_provider_json_response(
    raw_content: Any,
    response_model: type[TModel],
    *,
    provider_name: str,
) -> TModel:
    """Parse and Pydantic-validate raw JSON text/dict returned by an external LLM provider."""
    try:
        parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
    except (json.JSONDecodeError, TypeError) as exc:
        raise ProviderConfigError(
            f"{provider_name} returned invalid JSON for {response_model.__name__}: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ProviderConfigError(
            f"{provider_name} expected JSON object for {response_model.__name__}, got {type(parsed).__name__}."
        )
    try:
        return response_model.model_validate(parsed)
    except ValidationError as exc:
        raise ProviderConfigError(
            f"{provider_name} JSON failed {response_model.__name__} schema validation: {exc}"
        ) from exc


class LLMCompletionResult(BaseModel):
    """Normalized structured completion envelope returned by any provider."""

    provider: str
    model: str
    content: dict[str, Any]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None


class BaseLLMProvider(ABC):
    """Unified interface separating LangGraph agent orchestration from LLM vendor adapters."""

    provider_name: str
    model: str | None = None

    @abstractmethod
    def is_available(self) -> bool:
        """Return whether the provider is ready for inference without raising."""

    @abstractmethod
    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> TModel:
        """Execute a structured JSON completion validated into `response_model`."""

    def complete_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        """Execute a completion and return it inside a telemetry envelope (model/latency/tokens).

        Adapters that can read provider usage counters override this to attach token counts; the
        default implementation still measures per-call latency and names the configured model.
        """
        started = time.perf_counter()
        parsed = self.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            context_payload=context_payload,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        usage = getattr(self, "_last_usage", None) or {}
        return LLMCompletionResult(
            provider=self.provider_name,
            model=str(self.model or self.provider_name),
            content=parsed.model_dump(mode="json"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
        )
