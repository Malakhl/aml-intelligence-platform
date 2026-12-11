"""Zero-dependency deterministic offline provider for reproducible testing and CI."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel

from agents.providers.base import BaseLLMProvider

TModel = TypeVar("TModel", bound=BaseModel)


class DeterministicLLMProvider(BaseLLMProvider):
    """Offline provider that validates deterministic rule-synthesized payloads directly."""

    provider_name: str = "deterministic"

    def is_available(self) -> bool:
        return True

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> TModel:
        del system_prompt, user_prompt
        if context_payload is None:
            raise ValueError(
                "DeterministicLLMProvider requires pre-computed deterministic context_payload."
            )
        return response_model.model_validate(context_payload)
