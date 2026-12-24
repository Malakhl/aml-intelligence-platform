"""Optional Gemini LLM provider adapter using the OpenAI-compatible endpoint."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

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

_GEMINI_TOOL_CALL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{9,64}$")


_RETRY_DELAY_PATTERN = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def _rate_limit_error(message: str, response: httpx.Response) -> ProviderRateLimitError:
    """Build a 429 error carrying the provider's retry delay and quota scope when present."""
    body = response.text or ""
    retry_after: float | None = None
    header = response.headers.get("Retry-After", "").strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", header):
        retry_after = float(header)
    else:
        match = _RETRY_DELAY_PATTERN.search(body)
        if match:
            retry_after = float(match.group(1))
    scope: Literal["minute", "day", "unknown"] = "unknown"
    if re.search(r"per_?day", body, re.IGNORECASE):
        scope = "day"
    elif re.search(r"per_?minute", body, re.IGNORECASE):
        scope = "minute"
    return ProviderRateLimitError(message, retry_after_seconds=retry_after, quota_scope=scope)


def _has_valid_thought_signature(call: ToolCall) -> bool:
    extra = call.extra_content
    if not isinstance(extra, dict):
        return False
    google = extra.get("google")
    if not isinstance(google, dict):
        return False
    signature = google.get("thought_signature")
    return isinstance(signature, str) and bool(signature.strip())


def _validate_gemini_signed_history(
    messages: Sequence[ConversationMessage],
) -> None:
    """Reject assistant tool-call history whose first call lacks a Gemini thought_signature.

    Gemini attaches ``extra_content.google.thought_signature`` only to the first
    tool call in a parallel tool-call turn; subsequent calls in the same turn are
    intentionally left unsigned and must never have signatures fabricated.
    """
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            if not _has_valid_thought_signature(message.tool_calls[0]):
                raise ProviderRequestError(
                    "Cannot send unsigned assistant tool-call history to Gemini: "
                    "first tool call is missing valid extra_content.google.thought_signature."
                )


def _prepare_gemini_messages(
    messages: Sequence[ConversationMessage],
) -> list[dict[str, Any]]:
    """Serialize the exact conversation for Gemini.

    The request copy uses Gemini-safe tool-call IDs only when an ID is invalid for
    Gemini. Assistant tool calls and matching tool results are remapped together.
    The caller's conversation state is never modified.
    """
    id_map: dict[str, str] = {}
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            for call in message.tool_calls:
                if call.id not in id_map and not _GEMINI_TOOL_CALL_ID_PATTERN.fullmatch(
                    call.id
                ):
                    digest = hashlib.sha256(call.id.encode("utf-8")).hexdigest()[:16]
                    id_map[call.id] = f"call_{digest}"
    prepared: list[dict[str, Any]] = []
    for message in messages:
        payload = message.to_openai_message()
        if message.role == "assistant" and message.tool_calls:
            raw_calls = payload.get("tool_calls") or []
            for call, call_payload in zip(message.tool_calls, raw_calls, strict=False):
                if not isinstance(call_payload, dict):
                    continue
                if call.id in id_map:
                    call_payload["id"] = id_map[call.id]
                if call.extra_content is not None:
                    call_payload["extra_content"] = copy.deepcopy(call.extra_content)
        if message.role == "tool" and message.tool_call_id in id_map:
            payload["tool_call_id"] = id_map[message.tool_call_id]
        prepared.append(payload)
    return prepared


class GeminiLLMProvider(BaseLLMProvider):
    """Secondary OpenAI-compatible Gemini adapter with one HTTP attempt per call."""

    provider_name: str = "gemini"
    supports_tool_calling: bool = True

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
                "GEMINI_API_KEY must be set in environment configuration to use Gemini."
            )
        if not model or not model.strip():
            raise ProviderConfigError(
                "GEMINI_MODEL must be set in environment configuration to use Gemini."
            )
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def is_available(self) -> bool:
        return bool(self._api_key and self.model)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST once to the Gemini OpenAI-compatible chat completions endpoint."""
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.post(
                    "/chat/completions",
                    json=payload,
                    headers=self._headers(),
                )
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                f"Gemini request timed out after {self.timeout_seconds}s for model '{self.model}'."
            ) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            detail = str(exc.response.text or "")[:500]
            label = {
                400: "bad request",
                413: "payload too large",
                429: "rate limit",
            }.get(status, "http error")
            prefix = f"Gemini HTTP request failed: Gemini HTTP {status} ({label})"
            if status == 429:
                raise _rate_limit_error(f"{prefix}: {detail}", exc.response) from exc
            if status in {400, 401, 403, 404, 413, 422}:
                raise ProviderRequestError(f"{prefix}: {detail}") from exc
            if status >= 500:
                raise ProviderUnavailableError(f"{prefix}: {detail}", status_code=status) from exc
            raise ProviderRequestError(f"{prefix}: {detail}") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Gemini HTTP request failed: {exc}") from exc
        except ValueError as exc:
            raise ProviderUnavailableError(
                f"Gemini returned unexpected response envelope: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise ProviderUnavailableError(
                "Gemini returned unexpected response envelope: expected a JSON object."
            )
        return data

    def _structured_result(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> LLMCompletionResult:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        started = time.perf_counter()
        data = self._post_chat_completions(payload)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        try:
            raw_content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailableError(
                f"Gemini returned unexpected response envelope: {exc}",
                malformed_response=True,
            ) from exc
        try:
            parsed = validate_provider_json_response(
                raw_content, response_model, provider_name="gemini"
            )
        except ProviderConfigError as exc:
            # A malformed model response is a provider failure, never a success.
            raise ProviderUnavailableError(str(exc), malformed_response=True) from exc
        usage_block = data.get("usage")
        usage = usage_block if isinstance(usage_block, dict) else {}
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

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> TModel:
        del context_payload
        envelope = self._structured_result(system_prompt, user_prompt, response_model)
        return response_model.model_validate(envelope.content)

    def complete_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        del context_payload
        return self._structured_result(system_prompt, user_prompt, response_model)

    def _parse_tool_call(
        self,
        raw_call: Any,
        allowed_tools: dict[str, ToolDefinition],
        seen_ids: set[str],
    ) -> ToolCall:
        """Validate one Gemini tool call object without executing it."""
        if not isinstance(raw_call, dict):
            raise ProviderUnavailableError("Gemini tool call must be a JSON object.")
        call_id = raw_call.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ProviderUnavailableError("Gemini tool call is missing a non-empty 'id'.")
        call_id = call_id.strip()
        if call_id in seen_ids:
            raise ProviderUnavailableError(
                f"Gemini returned duplicate tool call id '{call_id}'."
            )
        seen_ids.add(call_id)

        call_type = raw_call.get("type", "function")
        if call_type != "function":
            raise ProviderUnavailableError(
                f"Unsupported Gemini tool call type '{call_type}'."
            )
        function = raw_call.get("function")
        if not isinstance(function, dict):
            raise ProviderUnavailableError(
                "Gemini tool call is missing the 'function' object."
            )
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ProviderUnavailableError(
                "Gemini tool call is missing a non-empty function name."
            )
        name = name.strip()
        if name not in allowed_tools:
            raise ProviderUnavailableError(
                f"Gemini requested a disallowed tool '{name}'."
            )

        raw_arguments = function.get("arguments")
        if isinstance(raw_arguments, str):
            cleaned = raw_arguments.strip()
            if not cleaned:
                raise ProviderUnavailableError(
                    f"Gemini tool '{name}' returned empty arguments."
                )
            try:
                arguments = json.loads(cleaned)
            except json.JSONDecodeError as exc:
                raise ProviderUnavailableError(
                    f"Gemini tool '{name}' returned malformed JSON arguments: {exc}"
                ) from exc
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            raise ProviderUnavailableError(
                f"Gemini tool '{name}' is missing string JSON arguments."
            )
        if not isinstance(arguments, dict):
            raise ProviderUnavailableError(
                f"Gemini tool '{name}' arguments must decode to a JSON object."
            )
        try:
            validate_tool_arguments(allowed_tools[name], arguments)
        except ProviderConfigError as exc:
            raise ProviderUnavailableError(
                f"Gemini tool '{name}' arguments failed validation: {exc}"
            ) from exc
        if "extra_content" in raw_call:
            raw_extra_content = raw_call.get("extra_content")
            if not isinstance(raw_extra_content, dict):
                raise ProviderUnavailableError(
                    "Gemini tool call 'extra_content' must be a JSON object."
                )
            extra_content: dict[str, Any] | None = copy.deepcopy(raw_extra_content)
        else:
            extra_content = None
        return ToolCall(
            id=call_id,
            type="function",
            function=ToolCallFunction(name=name, arguments=arguments),
            extra_content=extra_content,
        )

    def complete_with_tools(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition],
        tool_choice: str | ToolChoice | dict[str, Any] | None = None,
    ) -> ToolCompletionResult:
        """Run one native Gemini tool-calling completion and return the decision."""
        normalized_messages = validate_conversation(messages)
        normalized_tools = normalize_tool_definitions(tools)
        allowed_tools = {tool.name: tool for tool in normalized_tools}
        try:
            choice = ToolChoice.normalize(tool_choice)
        except (ValidationError, ValueError) as exc:
            raise ProviderConfigError(f"Invalid tool_choice: {exc}") from exc
        choice_payload = choice.to_openai_payload(set(allowed_tools))
        _validate_gemini_signed_history(normalized_messages)
        prepared_messages = _prepare_gemini_messages(normalized_messages)

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": prepared_messages,
            "tools": [tool.to_openai_tool() for tool in normalized_tools],
            "tool_choice": choice_payload,
        }
        serialized_size = len(json.dumps(payload, ensure_ascii=False))
        if serialized_size > MAX_TOOL_PAYLOAD_CHARS:
            raise ProviderConfigError(
                f"Gemini tool payload exceeds the maximum of {MAX_TOOL_PAYLOAD_CHARS} characters."
            )

        started = time.perf_counter()
        data = self._post_chat_completions(payload)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        try:
            choice_data = data["choices"][0]
            message = choice_data["message"]
            finish_reason = choice_data.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailableError(
                f"Gemini returned unexpected response envelope: {exc}"
            ) from exc
        if not isinstance(message, dict):
            raise ProviderUnavailableError("Gemini response message must be a JSON object.")

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ProviderUnavailableError(
                "Gemini response content must be a string or null."
            )
        raw_tool_calls = message.get("tool_calls")
        tool_calls: list[ToolCall] = []
        if raw_tool_calls is not None:
            if not isinstance(raw_tool_calls, list):
                raise ProviderUnavailableError(
                    "Gemini response tool_calls must be a list."
                )
            if len(raw_tool_calls) > MAX_TOOL_CALLS_PER_RESPONSE:
                raise ProviderUnavailableError(
                    f"Gemini response exceeds the maximum of {MAX_TOOL_CALLS_PER_RESPONSE} tool calls."
                )
            seen_ids: set[str] = set()
            tool_calls = [
                self._parse_tool_call(raw_call, allowed_tools, seen_ids)
                for raw_call in raw_tool_calls
            ]
        if content is None and not tool_calls:
            raise ProviderUnavailableError(
                "Gemini response contains neither assistant content nor tool calls."
            )

        usage_block = data.get("usage")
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
