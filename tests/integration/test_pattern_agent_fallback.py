"""Phase C1 integration tests: provider availability guard and deterministic fallback.

These tests simulate an unavailable Groq provider through `run_investigation()`.
No API call is made: the provider reports itself unavailable before any request.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import httpx
import pytest

from agents.graph import run_investigation
from agents.providers.base import (
    BaseLLMProvider,
    ConversationMessage,
    ToolChoice,
    ToolCompletionResult,
)
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.groq_adapter import GroqLLMProvider
from api.schemas import InvestigationDetailResponse
from core.config import Settings
from core.exceptions import ProviderConfigError
from graph.pattern_detector import detect_graph_patterns
from storage.repositories import InvestigationRepository
from storage.sqlite_db import initialize_database, sqlite_session
from tests.unit.test_agents_deterministic import _sample_paysim_assessment


class _UnavailableGroqProvider(GroqLLMProvider):
    """Real Groq adapter whose availability probe says the provider is down."""

    def is_available(self) -> bool:
        return False


class _InLoopFailingProvider(BaseLLMProvider):
    """Provider that looks available, then fails during the ReAct loop."""

    provider_name = "groq"
    supports_tool_calling = True
    model = "groq-react-model"

    def is_available(self) -> bool:
        return True

    def complete_structured(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Fallback must swap the graph to the deterministic provider")

    def complete_with_tools(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Any],
        tool_choice: str | ToolChoice | dict[str, Any] | None = None,
    ) -> ToolCompletionResult:
        del messages, tools, tool_choice
        raise ProviderConfigError("simulated mid-loop provider outage")


def _unavailable_groq() -> _UnavailableGroqProvider:
    return _UnavailableGroqProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk-unavailable-test-key",
        model="groq-react-model",
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(AssertionError("No HTTP call is allowed"))
        ),
    )


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "pattern_agent_mode": "react",
        "pattern_agent_deterministic_fallback": True,
    }
    values.update(overrides)
    return Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2], **values)


def test_unavailable_groq_runs_deterministic_fallback() -> None:
    assessment = _sample_paysim_assessment()
    result = run_investigation(
        assessment,
        provider=_unavailable_groq(),
        settings=_settings(),
        persist=False,
    )
    analysis = result["pattern_analysis"]
    assert analysis["final_status"] == "deterministic_fallback"
    assert analysis["deterministic_fallback_used"] is True
    assert analysis["iterations"] == 0
    assert analysis["execution_trace"] == []
    # Effective provider is deterministic; requested provider stays groq.
    assert analysis["provider"] == "deterministic"
    assert analysis["requested_provider"] == "groq"
    assert analysis["fallback_reason"] is not None
    assert "unavailable" in analysis["fallback_reason"]
    assert result["pattern_agent_fallback_reason"] == analysis["fallback_reason"]
    assert analysis["analyst_interpretation"] is None
    assert analysis["llm_declared_pattern_types"] == []
    assert any(
        "Deterministic fallback used" in item for item in analysis["investigation_limitations"]
    )
    assert analysis["pattern_report"]["dataset_id"] == "paysim"
    assert result["pattern_agent_mode"] == "react"
    assert "unavailable" in result["pattern_agent_fallback_reason"]
    # Downstream agents ran with the deterministic provider, and the run says so.
    assert result["provider_name"] == "deterministic"
    assert result["execution_mode"] == "deterministic_fallback"
    assert result["final_report"] is not None


def test_unavailable_groq_without_fallback_fails_at_provider_guard() -> None:
    assessment = _sample_paysim_assessment()
    with pytest.raises(ProviderConfigError, match="is not available"):
        run_investigation(
            assessment,
            provider=_unavailable_groq(),
            settings=_settings(pattern_agent_deterministic_fallback=False),
            persist=False,
        )


def test_unavailable_groq_keeps_guard_in_deterministic_pattern_mode() -> None:
    assessment = _sample_paysim_assessment()
    with pytest.raises(ProviderConfigError, match="is not available"):
        run_investigation(
            assessment,
            provider=_unavailable_groq(),
            settings=_settings(pattern_agent_mode="deterministic"),
            persist=False,
        )


def test_in_loop_provider_error_fallback_reason_is_propagated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agents.pattern_react_agent as react_module

    assessment = _sample_paysim_assessment()
    settings = _settings()

    def fake_resolve_executors(active_settings: Settings, overrides: Any) -> dict[str, Any]:
        del overrides

        def detect(dataset_id: str, record_id: str) -> dict[str, Any]:
            del dataset_id, record_id
            report = detect_graph_patterns(
                assessment.subgraph,
                settings=active_settings,
                typologies_cfg=active_settings.load_yaml_config("typologies.yaml"),
            )
            return report.model_dump(mode="json")

        def typologies(dataset_id: str | None = None) -> dict[str, Any]:
            del dataset_id
            return active_settings.load_yaml_config("typologies.yaml")

        return {
            "get_case_subgraph": lambda **kwargs: {},
            "detect_aml_patterns": detect,
            "get_typology_rules": typologies,
        }

    monkeypatch.setattr(react_module, "_resolve_executors", fake_resolve_executors)
    result = run_investigation(
        assessment,
        provider=_InLoopFailingProvider(),
        settings=settings,
        persist=False,
    )
    analysis = result["pattern_analysis"]
    assert analysis["final_status"] == "deterministic_fallback"
    assert analysis["deterministic_fallback_used"] is True
    assert analysis["provider"] == "deterministic"
    assert analysis["requested_provider"] == "groq"
    assert "simulated mid-loop provider outage" in analysis["fallback_reason"]
    assert result["pattern_agent_fallback_reason"] == analysis["fallback_reason"]
    assert result["provider_name"] == "deterministic"
    assert result["execution_mode"] == "deterministic_fallback"


def test_fallback_metadata_survives_persistence_and_api_response(tmp_path: Path) -> None:
    db_path = tmp_path / "investigations.db"
    assessment = _sample_paysim_assessment()
    result = run_investigation(
        assessment,
        provider=_unavailable_groq(),
        settings=_settings(),
        db_path=db_path,
        persist=True,
    )
    inv_id = result["investigation_id"]
    loaded = InvestigationRepository(db_path).get_investigation(inv_id)
    assert loaded is not None
    assert loaded["pattern_agent_mode"] == "react"
    assert loaded["pattern_agent_fallback_reason"] == result["pattern_agent_fallback_reason"]
    persisted_analysis = loaded["pattern_analysis"]
    assert persisted_analysis["final_status"] == "deterministic_fallback"
    assert persisted_analysis["provider"] == "deterministic"
    assert persisted_analysis["requested_provider"] == "groq"
    assert persisted_analysis["fallback_reason"] == result["pattern_agent_fallback_reason"]
    assert persisted_analysis["deterministic_fallback_used"] is True

    # Same validation the investigation router performs before returning the response.
    response = InvestigationDetailResponse.model_validate(loaded)
    body = response.model_dump(mode="json")
    assert body["pattern_agent_mode"] == "react"
    assert body["pattern_agent_fallback_reason"] == result["pattern_agent_fallback_reason"]
    assert body["pattern_analysis"]["requested_provider"] == "groq"
    assert body["pattern_analysis"]["provider"] == "deterministic"


def test_deterministic_mode_persistence_is_unchanged(tmp_path: Path) -> None:
    db_path = tmp_path / "deterministic.db"
    assessment = _sample_paysim_assessment()
    result = run_investigation(
        assessment,
        provider=DeterministicLLMProvider(),
        settings=_settings(pattern_agent_mode="deterministic"),
        db_path=db_path,
        persist=True,
    )
    assert "pattern_analysis" not in result
    assert "pattern_agent_fallback_reason" not in result
    loaded = InvestigationRepository(db_path).get_investigation(result["investigation_id"])
    assert loaded is not None
    assert loaded["pattern_analysis"] is None
    assert loaded["pattern_agent_mode"] == "deterministic"
    assert loaded["pattern_agent_fallback_reason"] is None
    response = InvestigationDetailResponse.model_validate(loaded)
    assert response.pattern_analysis is None
    assert response.pattern_agent_mode == "deterministic"
    assert response.pattern_agent_fallback_reason is None


def test_legacy_investigation_database_is_migrated_and_loads(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite_session(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE investigations (
                investigation_id        TEXT PRIMARY KEY,
                dataset_id              TEXT NOT NULL,
                record_id               TEXT NOT NULL,
                model_run_id            TEXT NOT NULL,
                execution_mode          TEXT NOT NULL,
                status                  TEXT NOT NULL,
                grounding_verified      INTEGER NOT NULL,
                grounding_warnings_json TEXT NOT NULL,
                recommended_action      TEXT NOT NULL,
                final_report_json       TEXT NOT NULL,
                analyst_disposition     TEXT,
                analyst_notes           TEXT,
                created_at              TEXT NOT NULL,
                updated_at              TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO investigations (
                investigation_id, dataset_id, record_id, model_run_id, execution_mode,
                status, grounding_verified, grounding_warnings_json, recommended_action,
                final_report_json, analyst_disposition, analyst_notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?);
            """,
            (
                "inv_legacy_1",
                "paysim",
                "ps_legacy_record",
                "run_legacy",
                "deterministic_fallback",
                "COMPLETED",
                1,
                "[]",
                "MONITOR",
                "{}",
                "2025-01-01T00:00:00+00:00",
                "2025-01-01T00:00:00+00:00",
            ),
        )

    initialize_database(db_path)
    # Migration is idempotent.
    initialize_database(db_path)

    with sqlite_session(db_path) as conn:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(investigations);")}
    assert {"pattern_agent_mode", "pattern_analysis_json", "pattern_agent_fallback_reason"} <= columns

    loaded = InvestigationRepository(db_path).get_investigation("inv_legacy_1")
    assert loaded is not None
    assert loaded["status"] == "COMPLETED"
    assert loaded["pattern_agent_mode"] is None
    assert loaded["pattern_analysis"] is None
    assert loaded["pattern_agent_fallback_reason"] is None

    response = InvestigationDetailResponse.model_validate(loaded)
    assert response.investigation_id == "inv_legacy_1"
    assert response.pattern_analysis is None
    assert response.pattern_agent_fallback_reason is None
