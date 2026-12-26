"""Optional Groq LLM provider adapter using environment-driven API key and model."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from agents.providers.base import (
    MAX_TOOL_CALLS_PER_RESPONSE,
    MAX_TOOL_PAYLOAD_CHARS,
    BaseLLMProvider,
    ConversationMessage,
    LLMCompletionMetadata,
    LLMCompletionResult,
    ToolCall,
    ToolCallFunction,
    ToolChoice,
    ToolCompletionResult,
    ToolDefinition,
    normalize_tool_definitions,
    validate_conversation,
    validate_provider_json_response,
    validate_tool_arguments,
)
from core.exceptions import (
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderUnavailableError,
)

TModel = TypeVar("TModel", bound=BaseModel)

MAX_RETRIES = 3
_RETRY_HINT_PATTERN = re.compile(
    r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes)\b",
    re.IGNORECASE,
)


def _parse_retry_after_header(value: str | None) -> float | None:
    """Parse a Retry-After header given as seconds or as an HTTP date."""
    if not value or not value.strip():
        return None
    text = value.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())


def _parse_retry_hint_from_body(body: str | None) -> float | None:
    """Parse provider retry hints such as 'Please try again in 14.9775s'."""
    if not body:
        return None
    match = _RETRY_HINT_PATTERN.search(body)
    if match is None:
        return None
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "ms":
        return amount / 1000.0
    if unit.startswith("m"):
        return amount * 60.0
    return amount


class GroqLLMProvider(BaseLLMProvider):
    """Separate optional adapter for Groq OpenAI-compatible chat completions."""

    provider_name: str = "groq"
    supports_tool_calling: bool = True

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str | None,
        temperature: float = 0.0,
        timeout_seconds: int = 60,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 1,
        max_retry_wait_seconds: float = 60.0,
        default_retry_wait_seconds: float = 1.0,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderConfigError(
                "GROQ_API_KEY must be set in environment configuration when LLM_PROVIDER=groq."
            )
        if not model or not model.strip():
            raise ProviderConfigError(
                "GROQ_MODEL must be set in environment configuration when LLM_PROVIDER=groq."
            )
        if not 0 <= int(max_retries) <= MAX_RETRIES:
            raise ProviderConfigError(
                f"Groq max_retries must be between 0 and {MAX_RETRIES}."
            )
        if max_retry_wait_seconds <= 0 or default_retry_wait_seconds <= 0:
            raise ProviderConfigError("Groq retry wait settings must be greater than 0 seconds.")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self.max_retries = int(max_retries)
        self.max_retry_wait_seconds = float(max_retry_wait_seconds)
        self.default_retry_wait_seconds = float(default_retry_wait_seconds)
        self._sleep = sleep or time.sleep

    def is_available(self) -> bool:
        return bool(self._api_key and self.model)

    def _retry_wait_seconds(self, response: httpx.Response) -> float:
        """Return a bounded positive wait from Retry-After or the provider retry hint."""
        header_wait = _parse_retry_after_header(response.headers.get("Retry-After"))
        hint_wait = header_wait
        if hint_wait is None:
            try:
                hint_wait = _parse_retry_hint_from_body(response.text)
            except Exception:
                hint_wait = None
        if hint_wait is None:
            return self.default_retry_wait_seconds
        return max(hint_wait, self.default_retry_wait_seconds)

    def _post_chat_completions(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        """POST once, with a bounded wait-and-retry on transient HTTP errors."""
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(
                    base_url=self.base_url,
                    timeout=self.timeout_seconds,
                    transport=self._transport,
                ) as client:
                    response = client.post("/chat/completions", json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                if not isinstance(data, dict):
                    raise ProviderConfigError(
                        "Groq returned unexpected response envelope: expected a JSON object."
                    )
                return data
            except httpx.TimeoutException as exc:
                error = ProviderUnavailableError(
                    f"Groq request timed out after {self.timeout_seconds}s for model '{self.model}'."
                )
                if attempt < self.max_retries:
                    self._sleep(self.default_retry_wait_seconds)
                    continue
                raise error from exc
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                detail = str(exc.response.text or "")[:500]
                label = {
                    400: "bad request",
                    413: "payload too large",
                    429: "rate limit",
                }.get(status, "http error")
                prefix = f"Groq HTTP request failed: Groq HTTP {status} ({label})"
                if status in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    wait = self._retry_wait_seconds(exc.response)
                    if wait > self.max_retry_wait_seconds:
                        error_cls = (
                            ProviderRateLimitError
                            if status == 429
                            else ProviderUnavailableError
                        )
                        raise error_cls(
                            f"{prefix}: retry wait {wait:.3f}s exceeds "
                            f"{self.max_retry_wait_seconds:.3f}s; not retrying: {detail}"
                        ) from exc
                    self._sleep(wait)
                    continue
                error_cls = (
                    ProviderRateLimitError
                    if status == 429
                    else ProviderUnavailableError
                    if status >= 500
                    else ProviderRequestError
                )
                raise error_cls(f"{prefix}: {detail}") from exc
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    self._sleep(self.default_retry_wait_seconds)
                    continue
                raise ProviderUnavailableError(f"Groq HTTP request failed: {exc}") from exc
            except ValueError as exc:
                raise ProviderConfigError(
                    f"Groq returned unexpected response envelope: {exc}"
                ) from exc
        raise ProviderConfigError("Groq returned no response.")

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
        data = self._post_chat_completions(payload, headers)
        try:
            raw_content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderConfigError(f"Groq returned unexpected response envelope: {exc}") from exc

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
        return validate_provider_json_response(raw_content, response_model, provider_name="groq")

    def complete_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        """Return the validated completion plus Groq `usage` token telemetry when present."""
        del context_payload
        raw_content, usage, latency_ms = self._request_payload(system_prompt, user_prompt)
        parsed = validate_provider_json_response(raw_content, response_model, provider_name="groq")
        return LLMCompletionResult(
            provider=self.provider_name,
            model=self.model,
            content=parsed.model_dump(mode="json"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
            requested_provider=self.provider_name,
            actual_provider=self.provider_name,
            deterministic_fallback=False,
        )

    def _parse_tool_call(
        self,
        raw_call: Any,
        allowed_tools: dict[str, ToolDefinition],
        seen_ids: set[str],
    ) -> ToolCall:
        """Validate one Groq tool call object without executing it."""
        if not isinstance(raw_call, dict):
            raise ProviderConfigError("Groq tool call must be a JSON object.")
        call_id = raw_call.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ProviderConfigError("Groq tool call is missing a non-empty 'id'.")
        call_id = call_id.strip()
        if call_id in seen_ids:
            raise ProviderConfigError(f"Groq returned duplicate tool call id '{call_id}'.")
        seen_ids.add(call_id)

        call_type = raw_call.get("type", "function")
        if call_type != "function":
            raise ProviderConfigError(f"Unsupported Groq tool call type '{call_type}'.")
        function = raw_call.get("function")
        if not isinstance(function, dict):
            raise ProviderConfigError("Groq tool call is missing the 'function' object.")
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ProviderConfigError("Groq tool call is missing a non-empty function name.")
        name = name.strip()
        if name not in allowed_tools:
            raise ProviderConfigError(f"Groq requested a disallowed tool '{name}'.")

        raw_arguments = function.get("arguments")
        if isinstance(raw_arguments, str):
            cleaned = raw_arguments.strip()
            if not cleaned:
                raise ProviderConfigError(f"Groq tool '{name}' returned empty arguments.")
            try:
                arguments = json.loads(cleaned)
            except json.JSONDecodeError as exc:
                raise ProviderConfigError(
                    f"Groq tool '{name}' returned malformed JSON arguments: {exc}"
                ) from exc
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            raise ProviderConfigError(
                f"Groq tool '{name}' is missing string JSON arguments."
            )
        if not isinstance(arguments, dict):
            raise ProviderConfigError(
                f"Groq tool '{name}' arguments must decode to a JSON object."
            )
        validate_tool_arguments(allowed_tools[name], arguments)
        return ToolCall(
            id=call_id,
            type="function",
            function=ToolCallFunction(name=name, arguments=arguments),
        )

    def complete_with_tools(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition],
        tool_choice: str | ToolChoice | dict[str, Any] | None = None,
    ) -> ToolCompletionResult:
        """Run one native Groq tool-calling completion and return the assistant decision."""
        normalized_messages = validate_conversation(messages)
        normalized_tools = normalize_tool_definitions(tools)
        allowed_tools = {tool.name: tool for tool in normalized_tools}
        try:
            choice = ToolChoice.normalize(tool_choice)
        except (ValidationError, ValueError) as exc:
            raise ProviderConfigError(f"Invalid tool_choice: {exc}") from exc
        choice_payload = choice.to_openai_payload(set(allowed_tools))

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [msg.to_openai_message() for msg in normalized_messages],
            "tools": [tool.to_openai_tool() for tool in normalized_tools],
            "tool_choice": choice_payload,
        }
        serialized_size = len(json.dumps(payload, ensure_ascii=False))
        if serialized_size > MAX_TOOL_PAYLOAD_CHARS:
            raise ProviderConfigError(
                f"Groq tool payload exceeds the maximum of {MAX_TOOL_PAYLOAD_CHARS} characters."
            )

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        data = self._post_chat_completions(payload, headers)

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        try:
            choice_data = data["choices"][0]
            message = choice_data["message"]
            finish_reason = choice_data.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderConfigError(f"Groq returned unexpected response envelope: {exc}") from exc
        if not isinstance(message, dict):
            raise ProviderConfigError("Groq response message must be a JSON object.")

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ProviderConfigError("Groq response content must be a string or null.")
        raw_tool_calls = message.get("tool_calls")
        tool_calls: list[ToolCall] = []
        if raw_tool_calls is not None:
            if not isinstance(raw_tool_calls, list):
                raise ProviderConfigError("Groq response tool_calls must be a list.")
            if len(raw_tool_calls) > MAX_TOOL_CALLS_PER_RESPONSE:
                raise ProviderConfigError(
                    f"Groq response exceeds the maximum of {MAX_TOOL_CALLS_PER_RESPONSE} tool calls."
                )
            seen_ids: set[str] = set()
            tool_calls = [
                self._parse_tool_call(raw_call, allowed_tools, seen_ids)
                for raw_call in raw_tool_calls
            ]
        if content is None and not tool_calls:
            raise ProviderConfigError(
                "Groq response contains neither assistant content nor tool calls."
            )

        usage_block = data.get("usage") if isinstance(data, dict) else None
        usage = usage_block if isinstance(usage_block, dict) else {}
        metadata = LLMCompletionMetadata(
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            requested_provider=self.provider_name,
            actual_provider=self.provider_name,
            deterministic_fallback=False,
        )
        return ToolCompletionResult(
            content=content,
            tool_calls=tool_calls,
            metadata=metadata,
        )
