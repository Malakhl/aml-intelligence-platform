"""Shared claim construction, trace recording, and structured LLM invocation utilities."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from agents.providers.base import BaseLLMProvider
from agents.state import (
    AgentName,
    ClaimSection,
    EvidenceReference,
    GroundedClaim,
    OperatorName,
    PredicateName,
    StructuredProposition,
)
from agents.verifier import render_canonical_statement

TModel = TypeVar("TModel", bound=BaseModel)


def _clean_ref_value(value: Any) -> float | int | str | bool:
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return str(value)


def make_grounded_claim(
    *,
    claim_id: str,
    section: ClaimSection,
    subject_id: str,
    predicate: PredicateName,
    operator: OperatorName,
    value: Any,
    evidence_refs: list[EvidenceReference],
    unit: str | None = None,
    attribute_key: str | None = None,
) -> GroundedClaim:
    """Build a strictly typed GroundedClaim with deterministically compiled canonical text."""
    clean_val = value.value if isinstance(value, Enum) else value
    prop = StructuredProposition(
        subject_id=str(subject_id),
        predicate=predicate,
        operator=operator,
        value=clean_val,
        unit=unit,
        attribute_key=attribute_key,
    )
    return GroundedClaim(
        claim_id=claim_id,
        section=section,
        proposition=prop,
        evidence_refs=evidence_refs,
        rendered_statement=render_canonical_statement(prop),
    )


def make_ref(record_id: str, source_path: str, expected_value: Any) -> EvidenceReference:
    """Construct an entity-bound EvidenceReference with normalized primitive value."""
    return EvidenceReference(
        record_id=str(record_id),
        source_path=source_path,
        expected_value=_clean_ref_value(expected_value),
    )


def run_structured_step(
    provider: BaseLLMProvider,
    *,
    system_prompt: str,
    user_prompt_context: dict[str, Any],
    response_model: type[TModel],
    deterministic_payload: dict[str, Any],
) -> tuple[TModel, dict[str, Any] | None]:
    """Execute structured provider synthesis over pre-computed grounded facts."""
    schema_hint = json.dumps(response_model.model_json_schema(), ensure_ascii=True)
    user_prompt = (
        "Synthesize strictly grounded JSON matching the response schema from this read-only quantitative context. "
        "Do NOT introduce external facts, unsupported claims, entity IDs, or ground-truth labels.\n\n"
        f"RESPONSE_SCHEMA:\n{schema_hint}\n\n"
        f"VERIFIED_CONTEXT_JSON:\n{json.dumps(user_prompt_context, default=str, ensure_ascii=True)}"
    )
    try:
        envelope = provider.complete_structured_with_metadata(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            context_payload=deterministic_payload,
        )
        model_out = response_model.model_validate(envelope.content)
    except ValidationError:
        # An answer that breaks the schema must not stop the investigation. The verified facts are
        # used instead, and the trace says so.
        return response_model.model_validate(deterministic_payload), {
            "provider": "deterministic",
            "requested_provider": getattr(
                provider, "requested_provider_name", provider.provider_name
            ),
            "actual_provider": "deterministic",
            "deterministic_fallback": True,
            "fallback_reason": "the answer did not match the response schema",
            "mode": "deterministic_fallback",
        }
    requested_provider = envelope.requested_provider or provider.provider_name
    actual_provider = envelope.actual_provider or envelope.provider
    deterministic_fallback = bool(envelope.deterministic_fallback)
    mode = (
        "deterministic_fallback"
        if deterministic_fallback
        else "deterministic"
        if actual_provider == "deterministic"
        else "llm"
    )
    token_usage = {
        "provider": actual_provider,
        "requested_provider": requested_provider,
        "actual_provider": actual_provider,
        "deterministic_fallback": deterministic_fallback,
        "fallback_reason": envelope.fallback_reason,
        "mode": mode,
        "model": envelope.model,
        "latency_ms": envelope.latency_ms,
        "prompt_tokens": envelope.prompt_tokens,
        "completion_tokens": envelope.completion_tokens,
    }
    return model_out, token_usage


def build_trace_record(
    *,
    agent_name: AgentName,
    iteration: int,
    input_digest: dict[str, Any],
    output_payload: dict[str, Any],
    latency_ms: float,
    token_usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one append-only trace entry compatible with SQLite `agent_execution_traces`."""
    return {
        "trace_id": f"tr_{agent_name}_{uuid.uuid4().hex[:10]}",
        "agent_name": agent_name,
        "iteration": int(iteration),
        "input_digest": input_digest,
        "output_payload": output_payload,
        "latency_ms": round(float(latency_ms), 3),
        "token_usage": token_usage,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
