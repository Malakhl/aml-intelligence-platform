"""Environment-driven factory returning the configured LLM provider adapter."""

from __future__ import annotations

from agents.providers.base import BaseLLMProvider
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.ollama_adapter import OllamaLLMProvider
from agents.providers.openai_adapter import OpenAILLMProvider
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.enums import LLMProviderKind


def create_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Instantiate the configured LLM provider without hardcoding credentials or model names."""
    if settings.llm_provider == LLMProviderKind.DETERMINISTIC:
        return DeterministicLLMProvider()

    if settings.llm_provider == LLMProviderKind.OLLAMA:
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    if settings.llm_provider == LLMProviderKind.OPENAI:
        api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        return OpenAILLMProvider(
            base_url=settings.openai_base_url,
            api_key=api_key,
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    raise ProviderConfigError(f"Unsupported LLM provider: {settings.llm_provider}")
