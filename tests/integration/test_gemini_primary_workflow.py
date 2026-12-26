"""LLM_PROVIDER=gemini end to end: mocked environment and transport, temporary SQLite only."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest

import agents.aml_tools as aml_tools
import agents.providers.factory as factory
import agents.providers.gemini_primary as gemini_primary
from agents.graph import run_investigation
from agents.planner_copilot import generate_investigation_plan
from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.providers.gemini_primary import GeminiPrimaryProvider
from agents.providers.gemini_quota import reset_shared_gemini_quota_guards
from agents.providers.groq_adapter import GroqLLMProvider
from agents.sar_react_agent import run_sar_react_agent
from api.schemas import InvestigationDetailResponse
from core.config import Settings
from core.exceptions import ProviderConfigError
from graph.pattern_detector import detect_graph_patterns
from storage.repositories import InvestigationRepository
from storage.sqlite_db import initialize_database
from tests.unit.test_agents_deterministic import _sample_paysim_assessment

ROOT = Path(__file__).resolve().parents[2]
BODY_MARKER = "PROVIDER-BODY-MUST-NOT-LEAK"
SECRET = "gemini-primary-secret-never-leak"
NODES = {"triage_agent", "explainability_agent", "compliance_agent", "supervisor_narrator_agent"}


class _FakeGemini:
    """Echo each node's grounded candidate, except for requests selected by `fail`."""

    def __init__(
        self, fail: Callable[[int, httpx.Request], httpx.Response | None] | None = None
    ) -> None:
        self.calls = 0
        self._fail = fail
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.calls += 1
            number = self.calls
        if self._fail is not None:
            failure = self._fail(number, request)
            if failure is not None:
                return failure
        prompt = json.loads(request.content)["messages"][-1]["content"]
        context = json.loads(prompt.split("VERIFIED_CONTEXT_JSON:\n", 1)[1])
        return _answer(json.dumps(context["grounded_candidate"]))


def _answer(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _status(status: int) -> Callable[[int, httpx.Request], httpx.Response]:
    return lambda _n, _r: httpx.Response(status, text=BODY_MARKER)


def _timeout(_number: int, request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


FAILURES = {
    "429": _status(429),
    "500": _status(500),
    "503": _status(503),
    "400": _status(400),
    "401": _status(401),
    "403": _status(403),
    "404": _status(404),
    "timeout": _timeout,
}


def _attempts(failure: str) -> int:
    """Only HTTP 503 is retried, and only once."""
    return 2 if failure == "503" else 1


@pytest.fixture(autouse=True)
def _gemini_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("GROQ_API_KEY", "GROQ_MODEL", "OPENAI_API_KEY", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")

    def _no_groq(*_: Any, **__: Any) -> Any:
        raise AssertionError("Groq must never be constructed when LLM_PROVIDER=gemini")

    monkeypatch.setattr(GroqLLMProvider, "__init__", _no_groq)
    monkeypatch.setattr(gemini_primary, "_RETRY_DELAY_SECONDS", 0.0)
    reset_shared_gemini_quota_guards()
    yield
    reset_shared_gemini_quota_guards()


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, project_root=ROOT, **overrides)


def _connect(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    monkeypatch.setattr(
        factory,
        "GeminiLLMProvider",
        partial(GeminiLLMProvider, transport=httpx.MockTransport(handler)),
    )


def _run(db_path: Path | None = None, **overrides: Any) -> dict[str, Any]:
    settings = _settings(**overrides)
    assessment = _sample_paysim_assessment()
    report = detect_graph_patterns(
        assessment.subgraph,
        settings=settings,
        typologies_cfg=settings.load_yaml_config("typologies.yaml"),
    )
    return run_investigation(
        assessment,
        pattern_report=report,
        settings=settings,
        db_path=db_path,
        persist=db_path is not None,
    )


def _modes(result: dict[str, Any]) -> dict[str, str]:
    return {t["agent_name"]: t["token_usage"]["mode"] for t in result["traces"]}


def test_environment_selects_gemini_without_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = factory.create_llm_provider(_settings())
    assert isinstance(provider, GeminiPrimaryProvider)
    assert provider.provider_name == "gemini"
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(ProviderConfigError):
        factory.create_llm_provider(_settings())
    monkeypatch.delenv("GEMINI_MODEL")
    with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY and GEMINI_MODEL"):
        factory.create_llm_provider(_settings())


def test_healthy_gemini_run_is_labelled_llm_and_persisted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _FakeGemini()
    _connect(monkeypatch, fake)
    result = _run(tmp_path / "ops.db")
    assert fake.calls == 4
    assert result["grounding_verified"] is True
    saved = result["persisted"]
    assert saved["execution_mode"] == "llm"
    assert (saved["requested_provider"], saved["actual_provider"]) == ("gemini", "gemini")
    assert saved["deterministic_fallback_used"] is False


@pytest.mark.parametrize("failure", list(FAILURES))
def test_total_failure_completes_deterministically(
    failure: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _FakeGemini(FAILURES[failure])
    _connect(monkeypatch, fake)
    result = _run(tmp_path / "ops.db")

    assert fake.calls == _attempts(failure)
    assert _modes(result) == dict.fromkeys(NODES, "deterministic_fallback")
    assert result["grounding_verified"] is True
    saved = result["persisted"]
    assert saved["execution_mode"] == "deterministic_fallback"
    assert (saved["requested_provider"], saved["actual_provider"]) == ("gemini", "deterministic")
    assert saved["deterministic_fallback_used"] is True
    InvestigationDetailResponse.model_validate(saved)
    text = json.dumps(result, default=str)
    assert BODY_MARKER not in text
    assert SECRET not in text


@pytest.mark.parametrize("failure", list(FAILURES))
@pytest.mark.parametrize("good_calls", [1, 2, 3])
def test_failure_at_any_node_keeps_earlier_work(
    good_calls: int, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail = FAILURES[failure]
    fake = _FakeGemini(lambda n, r: fail(n, r) if n > good_calls else None)
    _connect(monkeypatch, fake)
    result = _run()
    modes = list(_modes(result).values())
    assert fake.calls == good_calls + _attempts(failure)
    assert modes.count("llm") == good_calls
    assert modes.count("deterministic_fallback") == 4 - good_calls
    assert result["execution_mode"] == "mixed"
    assert result["deterministic_fallback_used"] is True
    assert set(result["actual_providers"]) == {"gemini", "deterministic"}
    assert result["grounding_verified"] is True


@pytest.mark.parametrize("bad_content", ["{not json", '{"unexpected": 1}', "[]"])
def test_malformed_answer_affects_only_that_node(
    bad_content: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeGemini(lambda n, _r: _answer(bad_content) if n == 3 else None)
    _connect(monkeypatch, fake)
    result = _run()
    assert fake.calls == 4
    modes = _modes(result)
    assert modes.pop("compliance_agent") == "deterministic_fallback"
    assert set(modes.values()) == {"llm"}


def test_quota_exhaustion_is_remembered_by_the_next_investigation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeGemini(_status(429))
    _connect(monkeypatch, fake)
    _run()
    second = _run()
    assert fake.calls == 1
    assert second["execution_mode"] == "deterministic_fallback"


def test_server_error_does_not_block_the_next_investigation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeGemini(lambda n, _r: httpx.Response(503) if n <= 2 else None)
    _connect(monkeypatch, fake)
    assert _run()["actual_provider"] == "deterministic"
    assert _run()["actual_provider"] == "gemini"


@pytest.mark.parametrize("busy_call", [1, 2, 3, 4])
def test_one_503_at_any_node_is_recovered(
    busy_call: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeGemini(lambda n, _r: httpx.Response(503) if n == busy_call else None)
    _connect(monkeypatch, fake)
    result = _run()
    assert fake.calls == 5
    assert set(_modes(result).values()) == {"llm"}
    assert result["actual_provider"] == "gemini"
    assert result["deterministic_fallback_used"] is False


def test_local_budget_stops_requests_before_the_provider_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeGemini()
    _connect(monkeypatch, fake)
    result = _run(gemini_max_requests_per_day=2)
    assert fake.calls == 2
    assert result["actual_providers"].count("deterministic") == 1


@pytest.mark.parametrize("failure", ["429", "503", "403", "timeout"])
def test_sar_react_agent_falls_back(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assessment = _sample_paysim_assessment()
    monkeypatch.setattr(aml_tools, "_score_case_with_track", lambda *_a, **_k: assessment)
    fake = _FakeGemini(FAILURES[failure])
    _connect(monkeypatch, fake)
    settings = _settings()
    result = run_sar_react_agent(
        "paysim",
        assessment.record_id,
        settings=settings,
        provider=factory.create_llm_provider(settings),
    )
    assert fake.calls == _attempts(failure)
    assert result.final_status == "deterministic_fallback"
    assert result.validated is True
    assert (result.requested_provider, result.actual_provider) == ("gemini", "deterministic")
    assert BODY_MARKER not in (result.fallback_reason or "")


def test_sar_loop_is_not_restarted_by_provider_error_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assessment = _sample_paysim_assessment()
    monkeypatch.setattr(aml_tools, "_score_case_with_track", lambda *_a, **_k: assessment)
    fake = _FakeGemini(lambda _n, _r: httpx.Response(400, text="tool_use_failed"))
    _connect(monkeypatch, fake)
    settings = _settings()
    run_sar_react_agent(
        "paysim",
        assessment.record_id,
        settings=settings,
        provider=factory.create_llm_provider(settings),
    )
    assert fake.calls == 1


def test_copilot_plan_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeGemini(_status(429))
    _connect(monkeypatch, fake)
    assessment = _sample_paysim_assessment()
    plan = generate_investigation_plan(
        question="Why is the risk score high?",
        dataset_id=assessment.dataset_id,
        record_id=assessment.record_id,
        settings=_settings(),
    )
    assert plan.planning_mode == "deterministic_planner"
    assert fake.calls == 1


def test_older_database_gains_provider_columns_without_losing_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = tmp_path / "old.db"
    _connect(monkeypatch, _FakeGemini())
    old_id = _run(db_path)["investigation_id"]
    conn = sqlite3.connect(db_path)
    for column in ("requested_provider", "actual_provider", "deterministic_fallback_used"):
        conn.execute(f"ALTER TABLE investigations DROP COLUMN {column}")
    conn.commit()
    conn.close()

    initialize_database(db_path)
    loaded = InvestigationRepository(db_path).get_investigation(old_id)
    assert loaded is not None
    assert loaded["requested_provider"] is None
    assert loaded["deterministic_fallback_used"] is None
    InvestigationDetailResponse.model_validate(loaded)


def test_auto_mode_tool_payload_reports_the_provider_that_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assessment = _sample_paysim_assessment()
    monkeypatch.setattr(aml_tools, "_score_case_with_track", lambda *_a, **_k: assessment)
    _connect(monkeypatch, _FakeGemini(_status(429)))
    payload = aml_tools.run_sar_investigation(
        "paysim", assessment.record_id, mode="auto", settings=_settings(), persist=False
    )
    assert payload["execution_mode"] == "deterministic_fallback"
    assert payload["requested_provider"] == "gemini"
    assert payload["actual_provider"] == "deterministic"
    assert payload["deterministic_fallback_used"] is True
