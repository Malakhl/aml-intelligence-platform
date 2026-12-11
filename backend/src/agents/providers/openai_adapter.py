"""Optional OpenAI LLM provider adapter using environment-driven API key and model."""

from __future__ import annotations

import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from agents.providers.base import LLMCompletionResult, BaseLLMProvider, validate_provider_json_response
from core.exceptions import ProviderConfigError

TModel = TypeVar("TModel", bound=BaseModel)


class OpenAILLMProvider(BaseLLMProvider):
    """Separate optional adapter for OpenAI chat completions (never uses hardcoded secrets/models)."""

    provider_name: str = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str | None,
        temperature: float = 0.0,
        timeout_seconds: int = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderConfigError(
                "OPENAI_API_KEY must be set in environment configuration when LLM_PROVIDER=openai."
            )
        if not model or not model.strip():
            raise ProviderConfigError(
                "OPENAI_MODEL must be set in environment configuration when LLM_PROVIDER=openai."
            )
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def is_available(self) -> bool:
        return bool(self._api_key and self.model)

    def _request_payload(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[Any, dict[str, int | None], float]:
        """POST to `/chat/completions` and return `(raw_content, usage, latency_ms)`."""
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.post("/chat/completions", json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
            raw_content = data["choices"][0]["message"]["content"]
        except httpx.TimeoutException as exc:
            raise ProviderConfigError(
                f"OpenAI request timed out after {self.timeout_seconds}s for model '{self.model}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderConfigError(f"OpenAI HTTP request failed: {exc}") from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderConfigError(f"OpenAI returned unexpected response envelope: {exc}") from exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        usage_block = data.get("usage") if isinstance(data, dict) else None
        usage = {
            "prompt_tokens": (usage_block or {}).get("prompt_tokens") if isinstance(usage_block, dict) else None,
            "completion_tokens": (usage_block or {}).get("completion_tokens") if isinstance(usage_block, dict) else None,
        }
        return raw_content, usage, latency_ms

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> TModel:
        del context_payload
        raw_content, _usage, _latency = self._request_payload(system_prompt, user_prompt)
        return validate_provider_json_response(raw_content, response_model, provider_name="openai")

    def complete_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        """Return the validated completion plus OpenAI `usage` token telemetry when present."""
        del context_payload
        raw_content, usage, latency_ms = self._request_payload(system_prompt, user_prompt)
        parsed = validate_provider_json_response(raw_content, response_model, provider_name="openai")
        return LLMCompletionResult(
            provider=self.provider_name,
            model=self.model,
            content=parsed.model_dump(mode="json"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
        )
