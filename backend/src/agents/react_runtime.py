"""Reusable bounded ReAct runtime: Reason -> Act -> Observe -> Final Answer.

The runtime drives a provider-native tool-calling loop. The LLM decides which
allowlisted tools to call from the observations it has seen. The runtime never
executes arbitrary code: every tool call is validated against a closed registry
before a controlled Python dispatcher runs it.

Decision summaries record only the selected tool, the validated arguments and a
short observation summary. Private model chain-of-thought is never stored.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    ToolCall,
    ToolCompletionResult,
    ToolDefinition,
    normalize_tool_definitions,
    validate_tool_arguments,
)
from core.exceptions import ProviderConfigError

ReActStatus = Literal["completed", "max_iterations", "provider_error"]

MAX_OBSERVATION_CHARS = 60_000


@dataclass(frozen=True)
class ReActTool:
    """One allowlisted tool: its provider definition plus its controlled executor."""

    definition: ToolDefinition
    executor: Callable[..., Any]


class ReActMessagePart(BaseModel):
    """Serializable conversation message for the execution trace."""

    model_config = ConfigDict(extra="forbid")

    role: str
    content: str | None = None
    tool_call_id: str | None = None


class ReActObservation(BaseModel):
    """One validated tool execution and its observation."""

    model_config = ConfigDict(extra="forbid")

    iteration: int = Field(ge=1)
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    status: Literal["ok", "error"]
    observation_summary: str
    observation: dict[str, Any]
    error: str | None = None
    latency_ms: float = Field(ge=0.0)


class ReActStep(BaseModel):
    """One provider turn: tool calls with observations, or the final answer."""

    model_config = ConfigDict(extra="forbid")

    iteration: int = Field(ge=1)
    decision_summary: str
    tool_calls: list[ReActObservation] = Field(default_factory=list)
    assistant_content: str | None = None
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None
    finish_reason: str | None = None


class ReActResult(BaseModel):
    """Bounded ReAct loop outcome with trace and aggregate telemetry."""

    model_config = ConfigDict(extra="forbid")

    final_answer: str | None = None
    status: ReActStatus
    steps: list[ReActStep] = Field(default_factory=list)
    iterations: int = Field(ge=0)
    provider: str
    model: str
    requested_provider: str | None = None
    actual_provider: str | None = None
    deterministic_fallback: bool = False
    providers_used: list[str] = Field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = Field(ge=0.0)
    error_message: str | None = None
    final_answer_rejections: list[str] = Field(default_factory=list)


def summarize_observation(tool_name: str, payload: Mapping[str, Any]) -> str:
    """Return a short, non-secret summary of one tool observation."""
    if tool_name == "get_case_subgraph":
        nodes = payload.get("nodes") or []
        edges = payload.get("edges") or []
        return (
            f"{payload.get('graph_ontology', 'unknown ontology')} with "
            f"{len(nodes)} nodes and {len(edges)} edges"
        )
    if tool_name == "detect_aml_patterns":
        counts = payload.get("pattern_counts") or {}
        detected = [str(k) for k, v in counts.items() if v]
        total = sum(int(v) for v in counts.values() if isinstance(v, int))
        return f"{total} pattern findings ({', '.join(detected) or 'none'})"
    if tool_name == "get_typology_rules":
        typologies = payload.get("typologies") or {}
        return f"{len(typologies)} typology rules"
    keys = ", ".join(sorted(str(k) for k in payload)[:6])
    return f"returned keys: {keys}"


def _serialize_payload(payload: Any) -> tuple[dict[str, Any], str]:
    """Normalize a tool result into a JSON-safe dict and a bounded JSON string."""
    if not isinstance(payload, dict):
        payload = {"result": payload}
    try:
        text = json.dumps(payload, default=str, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        payload = {"result": str(payload), "serialization_error": str(exc)}
        text = json.dumps(payload, ensure_ascii=False)
    if len(text) > MAX_OBSERVATION_CHARS:
        payload = {
            "truncated": True,
            "preview": text[:MAX_OBSERVATION_CHARS],
        }
        text = json.dumps(payload, ensure_ascii=False)
    return payload, text


def _compact_observation(
    value: Any,
    *,
    max_list_items: int,
    max_string_chars: int,
    depth: int = 0,
) -> Any:
    """Return a smaller JSON-safe observation while preserving evidence identifiers."""
    if depth >= 6:
        return "<compacted>"
    if isinstance(value, str):
        if len(value) <= max_string_chars:
            return value
        return value[:max_string_chars] + "...<truncated>"
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {
            str(key): _compact_observation(
                item,
                max_list_items=max_list_items,
                max_string_chars=max_string_chars,
                depth=depth + 1,
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        compacted = [
            _compact_observation(
                item,
                max_list_items=max_list_items,
                max_string_chars=max_string_chars,
                depth=depth + 1,
            )
            for item in list(value)[:max_list_items]
        ]
        if len(value) > max_list_items:
            compacted.append(f"<{len(value) - max_list_items} more items>")
        return compacted
    return str(value)[:max_string_chars]


class ReActRuntime:
    """Bounded, tool-allowlisted ReAct loop over a native tool-calling provider."""

    def __init__(
        self,
        *,
        provider: BaseLLMProvider,
        tools: Sequence[ReActTool],
        max_iterations: int = 5,
        tool_choice: str = "auto",
        compact_observations: bool = False,
        max_observation_list_items: int = 5,
        max_observation_string_chars: int = 1000,
        final_answer_validator: Callable[[str | None], str | None] | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ProviderConfigError("ReAct max_iterations must be >= 1.")
        if not tools:
            raise ProviderConfigError("ReAct runtime requires at least one tool.")
        definitions = normalize_tool_definitions([tool.definition for tool in tools])
        self._tools: dict[str, ReActTool] = {}
        for tool in tools:
            if tool.definition.name in self._tools:
                raise ProviderConfigError(f"Duplicate ReAct tool '{tool.definition.name}'.")
            self._tools[tool.definition.name] = tool
        self._definitions = definitions
        self._provider = provider
        self._max_iterations = int(max_iterations)
        self._tool_choice = tool_choice
        self._compact_observations = bool(compact_observations)
        self._max_observation_list_items = max(1, int(max_observation_list_items))
        self._max_observation_string_chars = max(1, int(max_observation_string_chars))
        self._final_answer_validator = final_answer_validator
        self._current_iteration = 0

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    @property
    def current_iteration(self) -> int:
        return self._current_iteration

    @property
    def remaining_iterations(self) -> int:
        return max(0, self._max_iterations - self._current_iteration)

    def _execute_tool_call(self, call: ToolCall, iteration: int) -> ReActObservation:
        """Validate and execute one tool call through the closed dispatcher."""
        started = time.perf_counter()
        tool_name = call.function.name
        arguments = dict(call.function.arguments)
        spec = self._tools.get(tool_name)
        if spec is None:
            return ReActObservation(
                iteration=iteration,
                tool_call_id=call.id,
                tool_name=tool_name,
                arguments=arguments,
                status="error",
                observation_summary="rejected: tool is not in the allowlist",
                observation={"error": f"Tool '{tool_name}' is not allowlisted."},
                error=f"Tool '{tool_name}' is not allowlisted.",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        try:
            validate_tool_arguments(spec.definition, arguments)
            payload = spec.executor(**arguments)
            safe_payload, _text = _serialize_payload(payload)
            if self._compact_observations:
                safe_payload = _compact_observation(
                    safe_payload,
                    max_list_items=self._max_observation_list_items,
                    max_string_chars=self._max_observation_string_chars,
                )
                safe_payload, _text = _serialize_payload(safe_payload)
            summary = summarize_observation(tool_name, safe_payload)
            return ReActObservation(
                iteration=iteration,
                tool_call_id=call.id,
                tool_name=tool_name,
                arguments=arguments,
                status="ok",
                observation_summary=summary,
                observation=safe_payload,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        except ProviderConfigError as exc:
            message = f"Invalid arguments for tool '{tool_name}': {exc}"
        except Exception as exc:  # Tool execution failures must not crash the loop.
            message = f"Tool '{tool_name}' execution failed: {type(exc).__name__}: {exc}"
        return ReActObservation(
            iteration=iteration,
            tool_call_id=call.id,
            tool_name=tool_name,
            arguments=arguments,
            status="error",
            observation_summary=f"error: {message[:240]}",
            observation={"error": message, "tool": tool_name},
            error=message,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )

    def _messages_for_trace(
        self, messages: Sequence[ConversationMessage]
    ) -> list[ReActMessagePart]:
        return [
            ReActMessagePart(
                role=message.role,
                content=(message.content or "")[:2000] or None,
                tool_call_id=message.tool_call_id,
            )
            for message in messages
        ]

    def run(
        self,
        *,
        system_prompt: str,
        user_message: str,
    ) -> ReActResult:
        """Run the bounded loop until a final answer or the iteration limit."""
        if not self._provider.supports_tool_calling:
            raise ProviderConfigError(
                f"{self._provider.provider_name} provider does not support native tool calling."
            )
        messages: list[ConversationMessage] = [
            ConversationMessage.system(system_prompt),
            ConversationMessage.user(user_message),
        ]
        steps: list[ReActStep] = []
        total_prompt = 0
        total_completion = 0
        started_all = time.perf_counter()
        status: ReActStatus = "max_iterations"
        final_answer: str | None = None
        error_message: str | None = None
        final_answer_rejections: list[str] = []

        for iteration in range(1, self._max_iterations + 1):
            self._current_iteration = iteration
            request_messages = messages
            if self._compact_observations and len(messages) > 4:
                tool_indices = [i for i, msg in enumerate(messages) if msg.role == "tool"]
                if len(tool_indices) > 1:
                    compacted = list(messages)
                    for idx in tool_indices[:-1]:
                        compacted[idx] = messages[idx].model_copy(
                            update={"content": "<compacted previous observation>"}
                        )
                    request_messages = compacted
            try:
                completion: ToolCompletionResult = self._provider.complete_with_tools(
                    messages=request_messages,
                    tools=self._definitions,
                    tool_choice=self._tool_choice,
                )
            except ProviderConfigError as exc:
                status = "provider_error"
                error_message = str(exc)
                break
            except Exception as exc:  # Malformed provider responses must stop safely.
                status = "provider_error"
                error_message = f"{type(exc).__name__}: {exc}"
                break

            if completion.metadata.prompt_tokens:
                total_prompt += int(completion.metadata.prompt_tokens)
            if completion.metadata.completion_tokens:
                total_completion += int(completion.metadata.completion_tokens)

            if completion.tool_calls:
                messages.append(completion.assistant_message())
                observations = [
                    self._execute_tool_call(call, iteration) for call in completion.tool_calls
                ]
                for observation in observations:
                    messages.append(
                        ConversationMessage.tool_result(
                            tool_call_id=observation.tool_call_id,
                            content=json.dumps(
                                observation.observation, default=str, ensure_ascii=False
                            ),
                        )
                    )
                decision_summary = "Selected " + ", ".join(
                    observation.tool_name for observation in observations
                )
                decision_summary += ". Observations: " + "; ".join(
                    f"{observation.tool_name} -> {observation.observation_summary}"
                    for observation in observations
                )
                steps.append(
                    ReActStep(
                        iteration=iteration,
                        decision_summary=decision_summary,
                        tool_calls=observations,
                        assistant_content=completion.content,
                        provider=completion.metadata.provider,
                        model=completion.metadata.model,
                        prompt_tokens=completion.metadata.prompt_tokens,
                        completion_tokens=completion.metadata.completion_tokens,
                        latency_ms=completion.metadata.latency_ms,
                        finish_reason=completion.metadata.finish_reason,
                    )
                )
                continue

            content = completion.content
            if content is None or not content.strip():
                status = "provider_error"
                error_message = "Provider returned neither tool calls nor final text."
                break
            if self._final_answer_validator is not None:
                rejection = self._final_answer_validator(content)
                if rejection:
                    rejection_text = str(rejection)[:500]
                    final_answer_rejections.append(rejection_text)
                    messages.append(ConversationMessage.assistant(content=content))
                    messages.append(
                        ConversationMessage.user(
                            f"Final answer rejected: {rejection_text}. "
                            "Continue the investigation with the available tools and "
                            "return only a valid final answer."
                        )
                    )
                    steps.append(
                        ReActStep(
                            iteration=iteration,
                            decision_summary=f"Final answer rejected: {rejection_text}",
                            tool_calls=[],
                            assistant_content=content,
                            provider=completion.metadata.provider,
                            model=completion.metadata.model,
                            prompt_tokens=completion.metadata.prompt_tokens,
                            completion_tokens=completion.metadata.completion_tokens,
                            latency_ms=completion.metadata.latency_ms,
                            finish_reason=completion.metadata.finish_reason,
                        )
                    )
                    continue
            messages.append(ConversationMessage.assistant(content=content))
            final_answer = content
            steps.append(
                ReActStep(
                    iteration=iteration,
                    decision_summary=f"Final answer produced after {iteration - 1} tool turn(s).",
                    tool_calls=[],
                    assistant_content=content,
                    provider=completion.metadata.provider,
                    model=completion.metadata.model,
                    prompt_tokens=completion.metadata.prompt_tokens,
                    completion_tokens=completion.metadata.completion_tokens,
                    latency_ms=completion.metadata.latency_ms,
                    finish_reason=completion.metadata.finish_reason,
                )
            )
            status = "completed"
            break

        elapsed = round((time.perf_counter() - started_all) * 1000.0, 3)
        requested_provider = getattr(
            self._provider, "requested_provider_name", self._provider.provider_name
        )
        providers_used: list[str] = []
        for step in steps:
            if step.provider not in providers_used:
                providers_used.append(step.provider)
        actual_provider = steps[-1].provider if steps else None
        model = steps[-1].model if steps else str(self._provider.model or self._provider.provider_name)
        return ReActResult(
            final_answer=final_answer,
            status=status,
            steps=steps,
            iterations=len(steps),
            provider=actual_provider or requested_provider,
            model=model,
            requested_provider=requested_provider,
            actual_provider=actual_provider,
            deterministic_fallback=False,
            providers_used=providers_used,
            prompt_tokens=total_prompt or None,
            completion_tokens=total_completion or None,
            latency_ms=elapsed,
            error_message=error_message,
            final_answer_rejections=final_answer_rejections,
        )
