"""Abstract base protocol and response contract for LLM providers."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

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
    requested_provider: str | None = None
    actual_provider: str | None = None
    deterministic_fallback: bool = False
    fallback_reason: str | None = None


class ToolCallFunction(BaseModel):
    """Validated tool function name and parsed JSON object arguments."""

    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Tool function name cannot be empty.")
        return cleaned


class ToolCall(BaseModel):
    """Normalized provider tool call with stable id, name, and typed arguments."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction
    extra_content: dict[str, Any] | None = None

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Tool call id cannot be empty.")
        return cleaned


class ToolDefinition(BaseModel):
    """Closed tool declaration converted to OpenAI-compatible function-calling format."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cleaned):
            raise ValueError("Tool name must match [A-Za-z0-9_-]{1,64}.")
        return cleaned

    @field_validator("parameters")
    @classmethod
    def validate_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict) or value.get("type") != "object":
            raise ValueError("Tool parameters must be a JSON Schema object with type='object'.")
        return value

    @classmethod
    def from_schema(cls, schema: Mapping[str, Any]) -> ToolDefinition:
        """Accept either a flat MCP-style schema or an OpenAI-compatible function tool wrapper."""
        if not isinstance(schema, Mapping):
            raise ProviderConfigError("Tool schema must be a mapping.")
        if schema.get("type") == "function" and isinstance(schema.get("function"), Mapping):
            fn = schema["function"]
        else:
            fn = schema
        name = fn.get("name")
        description = fn.get("description") or ""
        parameters = fn.get("parameters")
        if not name or not parameters:
            raise ProviderConfigError("Tool schema must include non-empty 'name' and 'parameters'.")
        return cls(name=name, description=str(description), parameters=dict(parameters))

    def to_openai_tool(self) -> dict[str, Any]:
        """Return the OpenAI-compatible function tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolChoice(BaseModel):
    """Tool selection policy: auto, none, required, or one named function."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["auto", "none", "required", "function"] = "auto"
    name: str | None = None

    @model_validator(mode="after")
    def validate_choice(self) -> ToolChoice:
        if self.mode == "function" and not (self.name and self.name.strip()):
            raise ValueError("ToolChoice name is required when mode='function'.")
        if self.mode != "function" and self.name is not None:
            raise ValueError("ToolChoice name is only allowed when mode='function'.")
        if self.name is not None:
            self.name = self.name.strip()
        return self

    @classmethod
    def normalize(
        cls,
        value: str | ToolChoice | Mapping[str, Any] | None,
    ) -> ToolChoice:
        if value is None:
            return cls(mode="auto")
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            mode = value.strip().lower()
            if mode not in {"auto", "none", "required"}:
                raise ProviderConfigError(
                    f"Unsupported tool_choice '{value}'. Expected auto, none, required, or a named function."
                )
            return cls(mode=mode)  # type: ignore[arg-type]
        if isinstance(value, Mapping):
            fn = value.get("function")
            if value.get("type") == "function" and isinstance(fn, Mapping) and fn.get("name"):
                try:
                    return cls(mode="function", name=str(fn["name"]))
                except (ValidationError, ValueError) as exc:
                    raise ProviderConfigError(f"Invalid tool_choice: {exc}") from exc
            raise ProviderConfigError(
                "tool_choice mapping must be {'type':'function','function':{'name':...}}."
            )
        raise ProviderConfigError("Unsupported tool_choice value.")

    def to_openai_payload(self, allowed_tool_names: set[str]) -> str | dict[str, Any]:
        if self.mode == "function":
            if self.name not in allowed_tool_names:
                raise ProviderConfigError(
                    f"tool_choice references unknown tool '{self.name}'."
                )
            return {"type": "function", "function": {"name": self.name}}
        return self.mode


class ConversationMessage(BaseModel):
    """Provider-neutral conversation message for system/user/assistant/tool roles."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @classmethod
    def system(cls, content: str) -> ConversationMessage:
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> ConversationMessage:
        return cls(role="user", content=content)

    @classmethod
    def assistant(
        cls,
        content: str | None = None,
        tool_calls: list[ToolCall] | None = None,
    ) -> ConversationMessage:
        return cls(role="assistant", content=content, tool_calls=tool_calls)

    @classmethod
    def tool_result(cls, tool_call_id: str, content: str) -> ConversationMessage:
        return cls(role="tool", content=content, tool_call_id=tool_call_id)

    @model_validator(mode="after")
    def validate_message(self) -> ConversationMessage:
        if self.role in {"system", "user"}:
            if self.content is None:
                raise ValueError(f"{self.role} message requires string content.")
            if self.tool_calls or self.tool_call_id:
                raise ValueError(f"{self.role} message cannot carry tool fields.")
        elif self.role == "assistant":
            if self.tool_call_id is not None:
                raise ValueError("assistant message cannot set tool_call_id.")
            if self.content is None and not self.tool_calls:
                raise ValueError("assistant message requires content or tool_calls.")
        else:
            if not self.tool_call_id or not self.tool_call_id.strip():
                raise ValueError("tool message requires non-empty tool_call_id.")
            if self.content is None:
                raise ValueError("tool message requires string content.")
            if self.tool_calls:
                raise ValueError("tool message cannot carry tool_calls.")
        return self

    def to_openai_message(self) -> dict[str, Any]:
        """Serialize into the OpenAI-compatible chat message shape."""
        message: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            message["content"] = self.content
        if self.role == "assistant" and self.tool_calls:
            message["content"] = self.content
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": call.type,
                    "function": {
                        "name": call.function.name,
                        "arguments": json.dumps(
                            call.function.arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    },
                }
                for call in self.tool_calls
            ]
        if self.role == "tool":
            message["tool_call_id"] = self.tool_call_id
        if self.name:
            message["name"] = self.name
        return message


class LLMCompletionMetadata(BaseModel):
    """Provider/model/token/latency telemetry for tool-calling completions."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None
    finish_reason: str | None = None
    requested_provider: str | None = None
    actual_provider: str | None = None
    deterministic_fallback: bool = False
    fallback_reason: str | None = None


class ToolCompletionResult(BaseModel):
    """Assistant response containing final text and/or validated tool calls."""

    model_config = ConfigDict(extra="forbid")

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    metadata: LLMCompletionMetadata

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def assistant_message(self) -> ConversationMessage:
        """Build the assistant message to append before executing tool calls."""
        return ConversationMessage.assistant(
            content=self.content,
            tool_calls=self.tool_calls or None,
        )


MAX_CONVERSATION_MESSAGES = 100
MAX_MESSAGE_CHARS = 100_000
MAX_TOOL_DEFINITIONS = 64
MAX_TOOL_CALLS_PER_RESPONSE = 32
MAX_TOOL_PAYLOAD_CHARS = 2_000_000


def validate_conversation(
    messages: Sequence[ConversationMessage | Mapping[str, Any]],
) -> list[ConversationMessage]:
    """Normalize messages and enforce bounded size limits before a provider request."""
    if not messages:
        raise ProviderConfigError("Conversation must include at least one message.")
    if len(messages) > MAX_CONVERSATION_MESSAGES:
        raise ProviderConfigError(
            f"Conversation exceeds the maximum of {MAX_CONVERSATION_MESSAGES} messages."
        )
    normalized: list[ConversationMessage] = []
    for item in messages:
        if isinstance(item, Mapping):
            try:
                msg = ConversationMessage.model_validate(dict(item))
            except ValidationError as exc:
                raise ProviderConfigError(f"Invalid conversation message: {exc}") from exc
        else:
            msg = item
        if msg.content is not None and len(msg.content) > MAX_MESSAGE_CHARS:
            raise ProviderConfigError(
                f"Message content exceeds the maximum of {MAX_MESSAGE_CHARS} characters."
            )
        normalized.append(msg)
    return normalized


def normalize_tool_definitions(
    tools: Sequence[ToolDefinition | Mapping[str, Any]],
) -> list[ToolDefinition]:
    """Normalize tool schemas and reject empty, oversized, or duplicate tool sets."""
    if not tools:
        raise ProviderConfigError("At least one tool definition is required for tool calling.")
    if len(tools) > MAX_TOOL_DEFINITIONS:
        raise ProviderConfigError(
            f"Tool list exceeds the maximum of {MAX_TOOL_DEFINITIONS} definitions."
        )
    normalized: list[ToolDefinition] = []
    seen: set[str] = set()
    for item in tools:
        try:
            definition = item if isinstance(item, ToolDefinition) else ToolDefinition.from_schema(item)
        except (ValidationError, ProviderConfigError) as exc:
            raise ProviderConfigError(f"Invalid tool definition: {exc}") from exc
        if definition.name in seen:
            raise ProviderConfigError(f"Duplicate tool definition '{definition.name}'.")
        seen.add(definition.name)
        normalized.append(definition)
    return normalized


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def validate_tool_arguments(definition: ToolDefinition, arguments: dict[str, Any]) -> None:
    """Validate tool arguments against declared required keys, allowed keys, and JSON types."""
    schema = definition.parameters
    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    missing = [key for key in required if key not in arguments]
    if missing:
        raise ProviderConfigError(
            f"Tool '{definition.name}' missing required arguments: {', '.join(missing)}."
        )
    if schema.get("additionalProperties") is False:
        unknown = [key for key in arguments if key not in properties]
        if unknown:
            raise ProviderConfigError(
                f"Tool '{definition.name}' received unknown arguments: {', '.join(unknown)}."
            )
    for key, value in arguments.items():
        prop = properties.get(key)
        if not isinstance(prop, Mapping):
            continue
        expected = prop.get("type")
        if isinstance(expected, str) and not _type_matches(value, expected):
            raise ProviderConfigError(
                f"Tool '{definition.name}' argument '{key}' must be of type '{expected}'."
            )
        if isinstance(expected, list) and not any(
            isinstance(t, str) and _type_matches(value, t) for t in expected
        ):
            raise ProviderConfigError(
                f"Tool '{definition.name}' argument '{key}' has an invalid type."
            )


class BaseLLMProvider(ABC):
    """Unified interface separating LangGraph agent orchestration from LLM vendor adapters."""

    provider_name: str
    model: str | None = None
    supports_tool_calling: bool = False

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
            requested_provider=self.provider_name,
            actual_provider=self.provider_name,
            deterministic_fallback=False,
        )

    def complete_with_tools(
        self,
        messages: Sequence[ConversationMessage | Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]],
        tool_choice: str | ToolChoice | Mapping[str, Any] | None = None,
    ) -> ToolCompletionResult:
        """Run one native tool-calling completion without executing any tool.

        Providers that do not support native tool calling keep using
        `complete_structured()` and raise `ProviderConfigError` here.
        """
        del messages, tools, tool_choice
        raise ProviderConfigError(
            f"{self.provider_name} provider does not support native tool calling."
        )
