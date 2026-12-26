"""Environment-driven factory returning the configured LLM provider adapter."""

from __future__ import annotations

from agents.providers.base import BaseLLMProvider
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.providers.gemini_primary import GeminiPrimaryProvider
from agents.providers.gemini_quota import get_shared_gemini_quota_guard
from agents.providers.ollama_adapter import OllamaLLMProvider
from agents.providers.openai_adapter import OpenAILLMProvider
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.enums import LLMProviderKind


def _create_gemini_adapter(settings: Settings) -> GeminiLLMProvider | None:
    """Build the raw Gemini adapter, or return None when Gemini is not configured."""
    api_key = (
        settings.gemini_api_key.get_secret_value().strip()
        if settings.gemini_api_key is not None
        else ""
    )
    model = settings.gemini_model
    if not api_key and not model:
        return None
    if not api_key:
        raise ProviderConfigError(
            "GEMINI_API_KEY must be set in environment configuration when GEMINI_MODEL is configured."
        )
    if not model:
        raise ProviderConfigError(
            "GEMINI_MODEL must be set in environment configuration when GEMINI_API_KEY is configured."
        )
    return GeminiLLMProvider(
        base_url=settings.gemini_base_url,
        api_key=api_key,
        model=model,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
    )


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

    if settings.llm_provider == LLMProviderKind.GEMINI:
        gemini = _create_gemini_adapter(settings)
        if gemini is None or settings.gemini_api_key is None:
            raise ProviderConfigError(
                "GEMINI_API_KEY and GEMINI_MODEL must be set in environment configuration "
                "when LLM_PROVIDER=gemini."
            )
        return GeminiPrimaryProvider(
            gemini=gemini,
            quota_guard=get_shared_gemini_quota_guard(
                api_key=settings.gemini_api_key.get_secret_value().strip(),
                model=gemini.model,
                max_requests_per_minute=settings.gemini_max_requests_per_minute,
                max_requests_per_day=settings.gemini_max_requests_per_day,
                max_concurrency=settings.gemini_max_concurrency,
                max_wait_seconds=settings.gemini_max_wait_seconds,
            ),
        )

    raise ProviderConfigError(f"Unsupported LLM provider: {settings.llm_provider}")
