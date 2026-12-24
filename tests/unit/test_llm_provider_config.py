"""Phase 01 unit tests for env-driven LLM providers and zero-secret configuration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.factory import create_llm_provider
from agents.providers.gemini_primary import GeminiPrimaryProvider
from agents.providers.groq_adapter import GroqLLMProvider
from agents.providers.ollama_adapter import OllamaLLMProvider
from agents.providers.openai_adapter import OpenAILLMProvider
from core.config import Settings
from core.exceptions import ConfigurationError, ProviderConfigError
from domain.enums import LLMProviderKind


class _SampleOutput(BaseModel):
    risk_summary: str
    score: float


def test_settings_defaults_have_zero_hardcoded_secrets_or_models(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "NEO4J_USER",
        "NEO4J_PASSWORD",
        "LLM_PROVIDER",
        "OLLAMA_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)
    assert settings.llm_provider == LLMProviderKind.DETERMINISTIC
    assert settings.neo4j_user is None
    assert settings.neo4j_password is None
    assert settings.ollama_model is None
    assert settings.openai_api_key is None
    assert settings.openai_model is None
    assert settings.gemini_api_key is None
    assert settings.gemini_model is None
    assert settings.gemini_base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert settings.enable_evaluation_label_endpoint is False

    with pytest.raises(ConfigurationError):
        settings.require_neo4j_credentials()


def test_settings_accepts_env_neo4j_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_USER", "neo4j_test")
    monkeypatch.setenv("NEO4J_PASSWORD", "test_secret_from_env")
    settings = Settings(_env_file=None)
    user, password = settings.require_neo4j_credentials()
    assert user == "neo4j_test"
    assert password == "test_secret_from_env"


def test_deterministic_provider_works_offline() -> None:
    settings = Settings(_env_file=None, llm_provider=LLMProviderKind.DETERMINISTIC)
    provider = create_llm_provider(settings)
    assert isinstance(provider, DeterministicLLMProvider)
    assert provider.is_available() is True

    result = provider.complete_structured(
        system_prompt="sys",
        user_prompt="user",
        response_model=_SampleOutput,
        context_payload={"risk_summary": "Verified offline", "score": 72.5},
    )
    assert result.risk_summary == "Verified offline"
    assert result.score == 72.5


def test_ollama_provider_requires_model_and_works_with_mock_transport() -> None:
    settings_missing = Settings(_env_file=None, llm_provider=LLMProviderKind.OLLAMA, ollama_model=None)
    with pytest.raises(ProviderConfigError):
        create_llm_provider(settings_missing)

    settings_ok = Settings(
        _env_file=None,
        llm_provider=LLMProviderKind.OLLAMA,
        ollama_model="local-test-model",
    )
    provider = create_llm_provider(settings_ok)
    assert isinstance(provider, OllamaLLMProvider)

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "local-test-model"
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps({"risk_summary": "Ollama ok", "score": 41.0})}},
        )

    mocked_provider = OllamaLLMProvider(
        base_url="http://localhost:11434",
        model="local-test-model",
        transport=httpx.MockTransport(_mock_handler),
    )
    assert mocked_provider.is_available() is True
    out = mocked_provider.complete_structured("sys", "usr", _SampleOutput)
    assert out.risk_summary == "Ollama ok"
    assert out.score == 41.0


def test_openai_provider_requires_key_and_model_and_works_with_mock_transport() -> None:
    settings_no_key = Settings(
        _env_file=None,
        llm_provider=LLMProviderKind.OPENAI,
        openai_api_key=None,
        openai_model="gpt-test",
    )
    with pytest.raises(ProviderConfigError):
        create_llm_provider(settings_no_key)

    settings_no_model = Settings(
        _env_file=None,
        llm_provider=LLMProviderKind.OPENAI,
        openai_api_key="sk-test-env",
        openai_model=None,
    )
    with pytest.raises(ProviderConfigError):
        create_llm_provider(settings_no_model)

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test-env"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"risk_summary": "OpenAI ok", "score": 88.0})}}
                ]
            },
        )

    mocked_provider = OpenAILLMProvider(
        base_url="https://api.openai.com/v1",
        api_key="sk-test-env",
        model="gpt-test",
        transport=httpx.MockTransport(_mock_handler),
    )
    out = mocked_provider.complete_structured("sys", "usr", _SampleOutput)
    assert out.risk_summary == "OpenAI ok"
    assert out.score == 88.0


def test_groq_is_no_longer_a_selectable_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(ValidationError, match="llm_provider"):
        Settings(_env_file=None)


def test_leftover_groq_environment_is_ignored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=gemini\nGROQ_API_KEY=gsk-test-env\nGROQ_MODEL=groq-test-model\n"
        "LLM_FAILOVER_ENABLED=true\nGEMINI_API_KEY=gemini-test-env\nGEMINI_MODEL=gemini-test-model\n",
        encoding="utf-8",
    )
    for var in ("LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(var, raising=False)
    provider = create_llm_provider(Settings(_env_file=env_file))
    assert isinstance(provider, GeminiPrimaryProvider)


def test_standalone_groq_adapter_requires_key_and_model_and_works_with_mock_transport() -> None:
    for api_key, model in ((None, "groq-test-model"), ("gsk-test-env", None)):
        with pytest.raises(ProviderConfigError):
            GroqLLMProvider(
                base_url="https://api.groq.com/openai/v1", api_key=api_key, model=model
            )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer gsk-test-env"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "groq-test-model"
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"risk_summary": "Groq ok", "score": 77.0})}}
                ],
                "usage": {"prompt_tokens": 21, "completion_tokens": 13},
            },
        )

    mocked_provider = GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk-test-env",
        model="groq-test-model",
        transport=httpx.MockTransport(_mock_handler),
    )
    out = mocked_provider.complete_structured("sys", "usr", _SampleOutput)
    assert out.risk_summary == "Groq ok"
    assert out.score == 77.0

    envelope = mocked_provider.complete_structured_with_metadata("sys", "usr", _SampleOutput)
    assert envelope.provider == "groq"
    assert envelope.model == "groq-test-model"
    assert (envelope.prompt_tokens, envelope.completion_tokens) == (21, 13)
    assert envelope.latency_ms is not None and envelope.latency_ms >= 0.0
    assert envelope.content["risk_summary"] == "Groq ok"


def test_groq_provider_wraps_timeout_malformed_json_and_schema_errors() -> None:
    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def _malformed_json_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{not valid json"}}]},
        )

    def _bad_schema_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"wrong_field": 123})}}]},
        )

    def _bad_envelope_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    timeout_provider = GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk-secret-never-leak",
        model="m",
        transport=httpx.MockTransport(_timeout_handler),
    )
    with pytest.raises(ProviderConfigError, match="timed out") as timeout_exc:
        timeout_provider.complete_structured("sys", "usr", _SampleOutput)
    assert "gsk-secret-never-leak" not in str(timeout_exc.value)

    malformed_provider = GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk-secret-never-leak",
        model="m",
        transport=httpx.MockTransport(_malformed_json_handler),
    )
    with pytest.raises(ProviderConfigError, match="invalid JSON"):
        malformed_provider.complete_structured("sys", "usr", _SampleOutput)

    bad_schema_provider = GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk-secret-never-leak",
        model="m",
        transport=httpx.MockTransport(_bad_schema_handler),
    )
    with pytest.raises(ProviderConfigError, match="schema validation") as schema_exc:
        bad_schema_provider.complete_structured("sys", "usr", _SampleOutput)
    assert "gsk-secret-never-leak" not in str(schema_exc.value)

    bad_envelope_provider = GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk-secret-never-leak",
        model="m",
        transport=httpx.MockTransport(_bad_envelope_handler),
    )
    with pytest.raises(ProviderConfigError, match="unexpected response envelope"):
        bad_envelope_provider.complete_structured("sys", "usr", _SampleOutput)


def test_groq_provider_http_error_does_not_leak_key() -> None:
    def _error_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid api key"})

    provider = GroqLLMProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk-secret-never-leak",
        model="m",
        transport=httpx.MockTransport(_error_handler),
    )
    with pytest.raises(ProviderConfigError, match="Groq HTTP request failed") as exc_info:
        provider.complete_structured("sys", "usr", _SampleOutput)
    assert "gsk-secret-never-leak" not in str(exc_info.value)


def test_ollama_envelope_reports_model_latency_and_token_usage() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "telemetry-model"
        return httpx.Response(
            200,
            json={
                "message": {"content": json.dumps({"risk_summary": "telem", "score": 55.0})},
                "prompt_eval_count": 321,
                "eval_count": 45,
            },
        )

    provider = OllamaLLMProvider(
        base_url="http://localhost:11434",
        model="telemetry-model",
        transport=httpx.MockTransport(_handler),
    )
    envelope = provider.complete_structured_with_metadata("sys", "usr", _SampleOutput)
    assert envelope.provider == "ollama"
    assert envelope.model == "telemetry-model"
    assert envelope.prompt_tokens == 321
    assert envelope.completion_tokens == 45
    assert envelope.latency_ms is not None and envelope.latency_ms >= 0.0
    assert envelope.content["risk_summary"] == "telem"


def test_openai_envelope_reports_usage_and_tolerates_missing_usage() -> None:
    def _with_usage(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"risk_summary": "ok", "score": 10.0})}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 7},
            },
        )

    def _without_usage(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"risk_summary": "ok", "score": 10.0})}}]},
        )

    provider = OpenAILLMProvider(
        base_url="https://api.openai.com/v1",
        api_key="sk-test-env",
        model="gpt-telemetry",
        transport=httpx.MockTransport(_with_usage),
    )
    envelope = provider.complete_structured_with_metadata("sys", "usr", _SampleOutput)
    assert envelope.model == "gpt-telemetry"
    assert (envelope.prompt_tokens, envelope.completion_tokens) == (12, 7)
    assert envelope.latency_ms is not None

    bare = OpenAILLMProvider(
        base_url="https://api.openai.com/v1",
        api_key="sk-test-env",
        model="gpt-telemetry",
        transport=httpx.MockTransport(_without_usage),
    )
    bare_envelope = bare.complete_structured_with_metadata("sys", "usr", _SampleOutput)
    assert bare_envelope.prompt_tokens is None
    assert bare_envelope.completion_tokens is None


def test_deterministic_envelope_names_provider_and_has_no_tokens() -> None:
    provider = DeterministicLLMProvider()
    envelope = provider.complete_structured_with_metadata(
        "sys",
        "usr",
        _SampleOutput,
        context_payload={"risk_summary": "offline", "score": 1.0},
    )
    assert envelope.provider == "deterministic"
    assert envelope.model == "deterministic"
    assert envelope.prompt_tokens is None and envelope.completion_tokens is None
    assert envelope.latency_ms is not None


def test_external_providers_wrap_timeout_malformed_json_and_schema_errors() -> None:
    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def _malformed_json_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "{not valid json"}})

    def _bad_schema_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"wrong_field": 123})}}]},
        )

    ollama_timeout = OllamaLLMProvider(
        base_url="http://localhost:11434",
        model="m",
        transport=httpx.MockTransport(_timeout_handler),
    )
    with pytest.raises(ProviderConfigError, match="timed out"):
        ollama_timeout.complete_structured("sys", "usr", _SampleOutput)

    ollama_malformed = OllamaLLMProvider(
        base_url="http://localhost:11434",
        model="m",
        transport=httpx.MockTransport(_malformed_json_handler),
    )
    with pytest.raises(ProviderConfigError, match="invalid JSON"):
        ollama_malformed.complete_structured("sys", "usr", _SampleOutput)

    openai_bad_schema = OpenAILLMProvider(
        base_url="https://api.openai.com/v1",
        api_key="sk-secret-never-leak",
        model="m",
        transport=httpx.MockTransport(_bad_schema_handler),
    )
    with pytest.raises(ProviderConfigError, match="schema validation") as exc_info:
        openai_bad_schema.complete_structured("sys", "usr", _SampleOutput)
    assert "sk-secret-never-leak" not in str(exc_info.value)
