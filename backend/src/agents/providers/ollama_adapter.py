"""Primary local Ollama LLM provider adapter using environment configuration."""

from __future__ import annotations

import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from agents.providers.base import LLMCompletionResult, BaseLLMProvider, validate_provider_json_response
from core.exceptions import ProviderConfigError

TModel = TypeVar("TModel", bound=BaseModel)


class OllamaLLMProvider(BaseLLMProvider):
    """Structured JSON completion adapter targeting a local Ollama HTTP endpoint."""

    provider_name: str = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str | None,
        temperature: float = 0.0,
        timeout_seconds: int = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ProviderConfigError(
                "OLLAMA_MODEL must be set in environment configuration when LLM_PROVIDER=ollama."
            )
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def is_available(self) -> bool:
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=min(self.timeout_seconds, 5),
                transport=self._transport,
            ) as client:
                response = client.get("/api/tags")
                return response.status_code == 200
        except httpx.HTTPError:
            return False

    def _request_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> tuple[Any, dict[str, int | None], float]:
        """POST to `/api/chat` and return `(raw_content, usage, latency_ms)`."""
        schema = response_model.model_json_schema()
        payload = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        started = time.perf_counter()
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.post("/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
            raw_content = data["message"]["content"]
        except httpx.TimeoutException as exc:
            raise ProviderConfigError(
                f"Ollama request timed out after {self.timeout_seconds}s for model '{self.model}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderConfigError(f"Ollama HTTP request failed: {exc}") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderConfigError(f"Ollama returned unexpected response envelope: {exc}") from exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        usage = {
            "prompt_tokens": data.get("prompt_eval_count") if isinstance(data, dict) else None,
            "completion_tokens": data.get("eval_count") if isinstance(data, dict) else None,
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
        raw_content, _usage, _latency = self._request_payload(system_prompt, user_prompt, response_model)
        return validate_provider_json_response(raw_content, response_model, provider_name="ollama")

    def complete_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        """Return the validated completion plus Ollama `prompt_eval_count`/`eval_count` telemetry."""
        del context_payload
        raw_content, usage, latency_ms = self._request_payload(system_prompt, user_prompt, response_model)
        parsed = validate_provider_json_response(raw_content, response_model, provider_name="ollama")
        return LLMCompletionResult(
            provider=self.provider_name,
            model=self.model,
            content=parsed.model_dump(mode="json"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
        )
