"""`execution_mode` names the source of the official report only: mocks and temporary SQLite."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import agents.nodes.supervisor_narrator_agent as supervisor
from agents.graph import _report_source, run_investigation
from agents.providers.deterministic import DeterministicLLMProvider
from agents.state import InvestigationReport
from api.schemas import InvestigationDetailResponse, InvestigationSummaryItem
from core.config import Settings
from domain.enums import ExecutionMode
from graph.pattern_detector import detect_graph_patterns
from reporting.sar_exporter import build_structured_sar_report, render_sar_html, render_sar_pdf
from storage.repositories import InvestigationRepository
from storage.sqlite_db import initialize_database
from tests.integration.test_gemini_primary_workflow import (
    FAILURES,
    ROOT,
    _answer,
    _connect,
    _FakeGemini,
    _gemini_env,  # noqa: F401 - autouse fixture: fake key, no Groq, no retry delay
)
from tests.integration.test_narrative_workflow import _bad_draft, _Narrator, _official, _run
from tests.unit.test_agents_deterministic import _sample_paysim_assessment
from tests.unit.test_narrative_validator import _paysim_draft

DET, GEM = "deterministic", "gemini"


def _fail_after(good_calls: int) -> _FakeGemini:
    return _FakeGemini(lambda n, r: FAILURES["400"](n, r) if n > good_calls else None)


# case: (transport, narrative setting, (mode, requested, actual providers, fallback used))
CASES: dict[str, tuple[Callable[[], Any] | None, bool, tuple[str, str, set[str], bool]]] = {
    "chosen": (None, False, ("deterministic", DET, {DET}, False)),
    "chosen_narrative_on": (None, True, ("deterministic", DET, {DET}, False)),
    "llm": (_FakeGemini, False, ("llm", GEM, {GEM}, False)),
    "one_of_four": (lambda: _fail_after(1), False, ("mixed", GEM, {GEM, DET}, True)),
    "three_of_four": (lambda: _fail_after(3), False, ("mixed", GEM, {GEM, DET}, True)),
    "all_failed": (lambda: _fail_after(0), False, ("deterministic_fallback", GEM, {DET}, True)),
    "narrative_accepted": (
        lambda: _Narrator(_paysim_draft()),
        True,
        ("deterministic", DET, {DET}, False),
    ),
    "narrative_corrected": (
        lambda: _Narrator(_bad_draft(), _paysim_draft()),
        True,
        ("deterministic", DET, {DET}, False),
    ),
    "narrative_rejected": (
        lambda: _Narrator(_bad_draft(), _bad_draft()),
        True,
        ("deterministic", DET, {DET}, False),
    ),
    "narrative_failed": (lambda: _fail_after(0), True, ("deterministic", DET, {DET}, False)),
}


def _run_case(name: str, monkeypatch: pytest.MonkeyPatch, db_path: Path) -> dict[str, Any]:
    transport, narrative_on, _ = CASES[name]
    if transport is None:
        return _run(db_path, enabled=narrative_on, provider=DeterministicLLMProvider())
    _connect(monkeypatch, transport())
    return _run(db_path, enabled=narrative_on)


@pytest.mark.parametrize("name", list(CASES))
def test_mode_is_consistent_in_the_result_database_api_and_audit_log(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mode, requested, actual, fallback = CASES[name][2]
    db_path = tmp_path / "ops.db"
    result = _run_case(name, monkeypatch, db_path)
    stored = InvestigationRepository(db_path).get_investigation(result["investigation_id"])
    response = InvestigationDetailResponse.model_validate(stored).model_dump(mode="json")
    for view in (result, response):
        assert view["execution_mode"] == mode
        assert view["requested_provider"] == requested
        assert set(view["actual_provider"].split(",")) == actual
        assert view["deterministic_fallback_used"] is fallback
    with sqlite3.connect(db_path) as conn:
        (details,) = conn.execute("SELECT details_json FROM audit_logs").fetchone()
    assert json.loads(details)["execution_mode"] == mode


def _sar(investigation: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return the packet and HTML with run-specific IDs, times, and the mode removed."""
    case = _sample_paysim_assessment()
    settings = Settings(_env_file=None, project_root=ROOT)
    rules = settings.load_yaml_config("typologies.yaml")
    sar = build_structured_sar_report(
        investigation=investigation,
        assessment=case,
        pattern_report=detect_graph_patterns(
            case.subgraph, settings=settings, typologies_cfg=rules
        ),
        typology_rules=rules,
    )
    assert sar.header.execution_mode == investigation["execution_mode"]
    assert render_sar_pdf(sar).startswith(b"%PDF")
    header = sar.header.model_copy(
        update={
            "report_id": "r",
            "investigation_id": "i",
            "report_generated_at": "t",
            "investigation_created_at": "t",
            "investigation_updated_at": "t",
            "execution_mode": "m",
        }
    )
    sar = sar.model_copy(update={"header": header})
    packet = sar.model_dump(mode="json")
    for step in packet["compiled_agent_narrative"]["agent_trace_steps"]:
        # Who wrote each step differs between the cases. The facts must not.
        for key in ("latency_ms", "provider", "model", "mode"):
            step.pop(key)
    # The two evidence agents run in parallel, so their order is not fixed.
    packet["compiled_agent_narrative"]["agent_trace_steps"].sort(key=lambda s: s["agent_name"])
    for order, step in enumerate(packet["compiled_agent_narrative"]["agent_trace_steps"]):
        step["step_order"] = order
    narrative = sar.compiled_agent_narrative.model_copy(update={"agent_trace_steps": []})
    return packet, render_sar_html(
        sar.model_copy(update={"compiled_agent_narrative": narrative})
    )


def test_official_report_and_sar_are_the_same_in_every_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    results = {n: _run_case(n, monkeypatch, tmp_path / f"{n}.db") for n in CASES}
    baseline = results["chosen"]
    packet, html = _sar(baseline["persisted"])
    for result in results.values():
        assert _official(result) == _official(baseline)
        assert _sar(result["persisted"]) == (packet, html)


# --- retry -----------------------------------------------------------------------------------


def _trace(agent: str, provider: str, *, fallback: bool = False) -> dict[str, Any]:
    return {
        "agent_name": agent,
        "token_usage": {"actual_provider": provider, "deterministic_fallback": fallback},
    }


@pytest.mark.parametrize(
    ("sources", "mode", "fallback"),
    [
        # Each agent lists its sources in the order it ran; only the last one counts.
        ({"a": [DET, GEM], "b": [GEM]}, "llm", False),
        ({"a": [GEM, DET], "b": [DET]}, "deterministic_fallback", True),
        ({"a": [GEM, DET], "b": [GEM]}, "mixed", True),
    ],
)
def test_only_the_last_trace_of_each_agent_counts(
    sources: dict[str, list[str]], mode: str, fallback: bool
) -> None:
    traces = [
        _trace(agent, provider, fallback=provider == DET)
        for agent, providers in sources.items()
        for provider in providers
    ]
    source = _report_source(traces, default_provider=GEM, llm_requested=True)
    assert (source[0], source[2]) == (mode, fallback)


def test_two_llm_providers_are_not_mixed_and_missing_usage_uses_the_default() -> None:
    traces = [_trace("a", GEM), _trace("b", "openai"), {"agent_name": "c", "token_usage": None}]
    source = _report_source(traces, default_provider=DET, llm_requested=True)
    assert source == ("llm", [GEM, "openai"], False)
    assert _report_source([], default_provider=GEM, llm_requested=True)[0] == "llm"
    assert _report_source([], default_provider=DET, llm_requested=False)[0] == "deterministic"


def test_supervisor_retry_that_falls_back_is_mixed(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(number: int, request: httpx.Request) -> httpx.Response | None:
        if number < 4:
            return None
        if number > 4:
            return FAILURES["400"](number, request)
        prompt = json.loads(request.content)["messages"][-1]["content"]
        report = json.loads(prompt.split("VERIFIED_CONTEXT_JSON:\n", 1)[1])["grounded_candidate"]
        report["executive_summary"] += " Account failed prior KYC checks."
        return _answer(json.dumps(report))

    _connect(monkeypatch, _FakeGemini(respond))
    result = _run(enabled=False)
    assert (result["retry_count"], result["grounding_verified"]) == (1, True)
    supervisor_modes = [t["token_usage"]["mode"] for t in result["traces"][-2:]]
    assert supervisor_modes == ["llm", "deterministic_fallback"]
    assert result["execution_mode"] == "mixed"


# --- the report could not be compiled --------------------------------------------------------


def _break_compilation(monkeypatch: pytest.MonkeyPatch, *, times: int) -> None:
    real, calls = supervisor.compile_closed_world_report, []

    def compile_report(state: Any) -> Any:
        calls.append(1)
        if len(calls) <= times:
            InvestigationReport.model_validate({})
        return real(state)

    monkeypatch.setattr(supervisor, "compile_closed_world_report", compile_report)


def test_failed_compilation_never_names_gemini_when_it_only_writes_the_narrative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _break_compilation(monkeypatch, times=1)
    _connect(monkeypatch, _Narrator(_paysim_draft()))
    result = _run()
    first, last = (t["token_usage"] for t in result["traces"][-2:])
    assert (first["mode"], first["actual_provider"]) == ("error_fallback", DET)
    assert first["deterministic_fallback"] is False
    assert "narrative" not in first and last["narrative"]["actual_provider"] == GEM
    assert (result["execution_mode"], result["actual_provider"]) == ("deterministic", DET)


def test_report_that_never_compiles_is_not_credited_to_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _break_compilation(monkeypatch, times=2)
    _connect(monkeypatch, _FakeGemini())
    result = _run(enabled=False)
    usage = result["traces"][-1]["token_usage"]
    assert (usage["mode"], usage["requested_provider"]) == ("error_fallback", GEM)
    assert (usage["actual_provider"], usage["deterministic_fallback"]) == (DET, True)
    assert result["status"] == "COMPLETED_WITH_WARNINGS"
    assert (result["execution_mode"], result["deterministic_fallback_used"]) == ("mixed", True)


# --- pattern agent and older rows ------------------------------------------------------------


class _UnavailableGemini(DeterministicLLMProvider):
    provider_name = GEM

    def is_available(self) -> bool:
        return False


@pytest.mark.parametrize(
    ("narrative_on", "mode"), [(False, "deterministic_fallback"), (True, "deterministic")]
)
def test_pattern_agent_fallback_stays_visible(narrative_on: bool, mode: str) -> None:
    result = run_investigation(
        _sample_paysim_assessment(),
        provider=_UnavailableGemini(),
        settings=Settings(
            _env_file=None,
            project_root=ROOT,
            pattern_agent_mode="react",
            pattern_agent_deterministic_fallback=True,
            llm_narrative_enabled=narrative_on,
        ),
        persist=False,
    )
    assert result["execution_mode"] == mode
    assert result["deterministic_fallback_used"] is True
    assert result["pattern_agent_fallback_reason"]


def test_older_rows_are_read_as_they_were_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = tmp_path / "ops.db"
    ids = {
        "deterministic_fallback": _run_case("chosen", monkeypatch, db_path)["investigation_id"],
        "llm": _run_case("one_of_four", monkeypatch, db_path)["investigation_id"],
    }
    query = "SELECT * FROM investigations ORDER BY investigation_id"
    with sqlite3.connect(db_path) as conn:
        for old_mode, investigation_id in ids.items():
            conn.execute(
                "UPDATE investigations SET execution_mode = ?, requested_provider = NULL, "
                "actual_provider = NULL, deterministic_fallback_used = NULL, "
                "narrative_json = NULL WHERE investigation_id = ?",
                (old_mode, investigation_id),
            )
        before = conn.execute(query).fetchall()
    initialize_database(db_path)
    repo = InvestigationRepository(db_path)
    for old_mode, investigation_id in ids.items():
        loaded = repo.get_investigation(investigation_id)
        assert InvestigationDetailResponse.model_validate(loaded).execution_mode == old_mode
        _sar(loaded or {})
    listed = [InvestigationSummaryItem.model_validate(row) for row in repo.list_investigations()]
    assert {item.execution_mode for item in listed} == set(ids)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute(query).fetchall() == before


def test_the_four_values() -> None:
    assert {m.value for m in ExecutionMode} == {
        "deterministic",
        "llm",
        "mixed",
        "deterministic_fallback",
    }
