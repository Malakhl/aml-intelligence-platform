"""LLM narrative in the Supervisor: mocked Gemini and temporary SQLite only."""

from __future__ import annotations

import copy
import json
import re
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import agents.narrative_validator as nv
import agents.narrative_writer as writer
from agents.graph import run_investigation
from agents.providers.deterministic import DeterministicLLMProvider
from api.schemas import InvestigationDetailResponse
from core.config import Settings
from domain.contracts import CanonicalRiskAssessment
from graph.pattern_detector import detect_graph_patterns
from reporting.sar_exporter import build_structured_sar_report, render_sar_html
from storage.repositories import InvestigationRepository
from storage.sqlite_db import initialize_database
from tests.integration.test_gemini_primary_workflow import (
    BODY_MARKER,
    FAILURES,
    NODES,
    ROOT,
    SECRET,
    _answer,
    _attempts,
    _connect,
    _FakeGemini,
    _gemini_env,  # noqa: F401 - autouse fixture: fake key, no Groq, no retry delay
)
from tests.unit.test_agents_deterministic import (
    _sample_elliptic_assessment,
    _sample_paysim_assessment,
)
from tests.unit.test_narrative_validator import _elliptic_draft, _paysim_draft

OFFICIAL_FIELDS = (
    "final_report",
    "recommended_action",
    "grounding_verified",
    "grounding_warnings",
    "status",
    "retry_count",
    "verification_result",
    "triage_findings",
    "explainability_report",
    "compliance_assessment",
)
REJECTED_WORD = "casino"
FRONTEND_FIXTURE = ROOT / "frontend/src/test/fixtures/narrative.json"

Step = dict[str, Any] | str | Callable[[int, httpx.Request], httpx.Response]


class _Narrator:
    """Play the given answers in order. An unexpected extra request fails the test."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            messages = json.loads(request.content)["messages"]
            self.prompts.append("\n".join(message["content"] for message in messages))
            step = self.steps.pop(0)
        if callable(step):
            return step(len(self.prompts), request)
        return _answer(step if isinstance(step, str) else json.dumps(step))


def _bad_draft() -> dict[str, Any]:
    draft = _paysim_draft()
    draft["sentences"][1]["text"] = (
        "The feature {{ex_shap_0}} raises the risk estimate for a casino."
    )
    return draft


def _run(
    db_path: Path | None = None,
    *,
    enabled: bool = True,
    assessment: CanonicalRiskAssessment | None = None,
    provider: Any = None,
) -> dict[str, Any]:
    settings = Settings(_env_file=None, project_root=ROOT, llm_narrative_enabled=enabled)
    case = assessment or _sample_paysim_assessment()
    report = detect_graph_patterns(
        case.subgraph,
        settings=settings,
        typologies_cfg=settings.load_yaml_config("typologies.yaml"),
    )
    return run_investigation(
        case,
        pattern_report=report,
        settings=settings,
        provider=provider,
        db_path=db_path,
        persist=db_path is not None,
    )


def _official(result: dict[str, Any]) -> dict[str, Any]:
    return {key: result[key] for key in OFFICIAL_FIELDS}


@pytest.fixture(scope="module")
def official() -> dict[str, Any]:
    return _official(_run(enabled=False, provider=DeterministicLLMProvider()))


# --- off by default --------------------------------------------------------------------------


def test_feature_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_NARRATIVE_ENABLED", raising=False)
    assert Settings(_env_file=None).llm_narrative_enabled is False
    monkeypatch.setenv("LLM_NARRATIVE_ENABLED", "true")
    assert Settings(_env_file=None).llm_narrative_enabled is True
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "LLM_NARRATIVE_ENABLED=false" in template


def test_off_keeps_the_four_agent_calls_and_adds_no_narrative(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bodies: list[str] = []

    def record(_number: int, request: httpx.Request) -> None:
        bodies.append(request.content.decode())

    fake = _FakeGemini(record)
    _connect(monkeypatch, fake)
    monkeypatch.setattr(writer, "build_narrative_facts", None)  # any use would fail
    result = _run(tmp_path / "ops.db", enabled=False)
    assert fake.calls == 4
    assert all("grounded_candidate" in body for body in bodies)
    assert not any("NARRATIVE_CONTEXT_JSON" in body for body in bodies)
    assert "narrative" not in result
    assert result["persisted"]["narrative"] is None
    assert {t["token_usage"]["mode"] for t in result["traces"]} == {"llm"}


def test_deterministic_provider_is_unchanged_when_the_feature_is_on(
    official: dict[str, Any],
) -> None:
    result = _run(provider=DeterministicLLMProvider())
    assert "narrative" not in result
    assert _official(result) == official


# --- accepted narrative ----------------------------------------------------------------------


@pytest.mark.parametrize("dataset", ["paysim", "elliptic"])
def test_accepted_narrative_uses_one_request_and_is_stored_separately(
    dataset: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paysim = dataset == "paysim"
    case = _sample_paysim_assessment() if paysim else _sample_elliptic_assessment()
    fake = _Narrator(_paysim_draft() if paysim else _elliptic_draft())
    _connect(monkeypatch, fake)
    result = _run(tmp_path / "ops.db", assessment=case)

    assert len(fake.prompts) == 1
    narrative = result["persisted"]["narrative"]
    assert narrative["source"] == "gemini"
    assert narrative["attempts"] == 1
    assert narrative["rejection_codes"] == []
    assert narrative["fallback_reason"] is None
    assert narrative["model"] == "gemini-test-model"
    assert narrative["prompt_version"] == writer.PROMPT_VERSION
    assert narrative["sentences"] != result["final_report"]["sentence_bindings"]
    assert result["narrative"] == narrative

    baseline = _run(enabled=False, assessment=case, provider=DeterministicLLMProvider())
    assert _official(result) == _official(baseline)
    InvestigationDetailResponse.model_validate(result["persisted"])


def test_traces_keep_the_report_source_and_the_narrative_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(monkeypatch, _Narrator(_paysim_draft()))
    result = _run()
    usage = {t["agent_name"]: t["token_usage"] for t in result["traces"]}
    assert set(usage) == set(NODES)
    assert {u["actual_provider"] for u in usage.values()} == {"deterministic"}
    assert {u["mode"] for u in usage.values()} == {"deterministic"}
    assert [name for name, u in usage.items() if "narrative" in u] == ["supervisor_narrator_agent"]
    narrative = usage["supervisor_narrator_agent"]["narrative"]
    assert (narrative["requested_provider"], narrative["actual_provider"]) == ("gemini", "gemini")
    assert (narrative["mode"], narrative["model"]) == ("llm", "gemini-test-model")
    assert narrative["deterministic_fallback"] is False


@pytest.mark.parametrize(
    ("name", "steps"),
    [
        ("accepted", [_paysim_draft()]),
        ("corrected", [_bad_draft(), _paysim_draft()]),
        ("rejected", [_bad_draft(), _bad_draft()]),
    ],
)
def test_frontend_fixture_matches_the_api_response(
    name: str, steps: list[Step], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The frontend tests render this file, and `tsc` checks it against the TypeScript types."""
    _connect(monkeypatch, _Narrator(*steps))
    db_path = tmp_path / "ops.db"
    investigation_id = _run(db_path)["investigation_id"]
    stored = InvestigationRepository(db_path).get_investigation(investigation_id)
    response = InvestigationDetailResponse.model_validate(stored).model_dump(mode="json")
    assert response["narrative"].pop("latency_ms") >= 0

    fixture = json.loads(FRONTEND_FIXTURE.read_text(encoding="utf-8"))
    assert fixture["final_report"] == response["final_report"]
    assert fixture["recommended_action"] == response["recommended_action"]
    expected = dict(fixture["narratives"][name])
    assert expected.pop("latency_ms") >= 0
    assert expected == response["narrative"]
    assert REJECTED_WORD not in json.dumps(response)


# --- rejection, failure, fallback ------------------------------------------------------------


def _assert_canonical_fallback(result: dict[str, Any], official: dict[str, Any]) -> None:
    narrative = result["narrative"]
    assert narrative["source"] == "deterministic"
    assert narrative["sentences"] == official["final_report"]["sentence_bindings"]
    assert narrative["fallback_reason"]
    assert _official(result) == official
    # The narrative failed; the report did not.
    assert result["execution_mode"] == "deterministic"
    assert result["deterministic_fallback_used"] is False
    usage = result["traces"][-1]["token_usage"]
    assert usage["deterministic_fallback"] is False
    assert usage["narrative"]["requested_provider"] == "gemini"
    assert usage["narrative"]["deterministic_fallback"] is True
    assert usage["narrative"]["fallback_reason"] == narrative["fallback_reason"]


def test_one_correction_attempt_can_succeed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, official: dict[str, Any]
) -> None:
    fake = _Narrator(_bad_draft(), _paysim_draft())
    _connect(monkeypatch, fake)
    db_path = tmp_path / "ops.db"
    result = _run(db_path)
    assert len(fake.prompts) == 2
    assert "previous_draft_rejected" not in fake.prompts[0]
    context = json.loads(fake.prompts[1].split("NARRATIVE_CONTEXT_JSON:\n", 1)[1])
    assert context["previous_draft_rejected"] == [
        {
            "rule": "N6",
            "sentence_index": 1,
            "claim_ids": ["ex_shap_0"],
            "fix": writer._ADVICE["N6"],
        }
    ]
    assert REJECTED_WORD not in fake.prompts[1]
    assert result["narrative"]["source"] == "gemini"
    assert result["narrative"]["attempts"] == 2
    assert result["narrative"]["rejection_codes"] == [["N6"]]
    assert _official(result) == official

    # The rejected text is kept in the database only.
    assert REJECTED_WORD not in json.dumps(result, default=str)
    with sqlite3.connect(db_path) as conn:
        raw = conn.execute("SELECT narrative_json FROM investigations").fetchone()[0]
        traces = conn.execute("SELECT group_concat(output_payload_json) FROM agent_execution_traces")
        assert REJECTED_WORD not in traces.fetchone()[0]
    assert REJECTED_WORD in json.dumps(json.loads(raw)["rejected_drafts"])


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (_bad_draft(), "N6"),
        ("not json", "N1"),
        ('{"sentences": []}', "N1"),
        (json.dumps({**_paysim_draft(), "risk_score": 1}), "N1"),
        (json.dumps({**_paysim_draft(), "recommended_action": "DISMISS_LOW_RISK"}), "N1"),
    ],
)
def test_two_rejections_use_the_canonical_text(
    answer: Step, code: str, monkeypatch: pytest.MonkeyPatch, official: dict[str, Any]
) -> None:
    fake = _Narrator(answer, answer)
    _connect(monkeypatch, fake)
    result = _run()
    assert len(fake.prompts) == 2
    _assert_canonical_fallback(result, official)
    assert result["narrative"]["rejection_codes"] == [[code], [code]]
    assert result["narrative"]["fallback_reason"] == "narrative rejected by the validator"


@pytest.mark.parametrize("failure", list(FAILURES))
def test_provider_failure_uses_the_canonical_text(
    failure: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, official: dict[str, Any]
) -> None:
    fake = _FakeGemini(FAILURES[failure])
    _connect(monkeypatch, fake)
    result = _run(tmp_path / "ops.db")
    assert fake.calls == _attempts(failure)
    _assert_canonical_fallback(result, official)
    text = json.dumps(result, default=str)
    assert BODY_MARKER not in text and SECRET not in text


def test_failure_during_the_correction_uses_the_canonical_text(
    monkeypatch: pytest.MonkeyPatch, official: dict[str, Any]
) -> None:
    fake = _Narrator(_bad_draft(), FAILURES["429"])
    _connect(monkeypatch, fake)
    result = _run()
    assert len(fake.prompts) == 2
    _assert_canonical_fallback(result, official)
    assert result["narrative"]["rejection_codes"] == [["N6"]]


def test_worst_case_is_four_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    busy = FAILURES["503"]
    fake = _Narrator(busy, _bad_draft(), busy, _bad_draft())
    _connect(monkeypatch, fake)
    assert _run()["narrative"]["source"] == "deterministic"
    assert len(fake.prompts) == 4


def test_unexpected_error_never_fails_the_investigation(
    monkeypatch: pytest.MonkeyPatch, official: dict[str, Any]
) -> None:
    def crash(*_: Any) -> Any:
        raise KeyError("bug")

    monkeypatch.setattr(writer, "validate_narrative", crash)
    _connect(monkeypatch, _Narrator(_paysim_draft()))
    _assert_canonical_fallback(_run(), official)


def test_unverified_report_is_never_sent(official: dict[str, Any]) -> None:
    case = _sample_paysim_assessment()
    outcome = writer.write_narrative(
        object.__new__(type("NoCalls", (DeterministicLLMProvider,), {})),
        copy.deepcopy(official["final_report"]),
        case,
        None,  # type: ignore[arg-type]
        {},
        report_verified=False,
    )
    assert outcome.payload["attempts"] == 0
    assert outcome.payload["source"] == "deterministic"


# --- what is sent ----------------------------------------------------------------------------


def test_prompt_has_no_identifiers_and_no_finished_text(
    monkeypatch: pytest.MonkeyPatch, official: dict[str, Any]
) -> None:
    fake = _Narrator(_paysim_draft())
    _connect(monkeypatch, fake)
    _run()
    prompt = fake.prompts[0]
    case = _sample_paysim_assessment()
    assert case.record_id not in prompt
    assert not re.search(r"\bC(099|100|200)\b", prompt)
    assert "grounded_candidate" not in prompt
    assert "rendered_statement" not in prompt
    for binding in official["final_report"]["sentence_bindings"]:
        assert binding["text"] not in prompt


@pytest.mark.parametrize("dataset", ["paysim", "elliptic"])
def test_prompt_offers_every_word_a_valid_draft_needs(
    dataset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    paysim = dataset == "paysim"
    draft = _paysim_draft() if paysim else _elliptic_draft()
    fake = _Narrator(draft)
    _connect(monkeypatch, fake)
    _run(assessment=_sample_paysim_assessment() if paysim else _sample_elliptic_assessment())
    context = json.loads(fake.prompts[0].split("NARRATIVE_CONTEXT_JSON:\n", 1)[1])
    facts = {fact["claim_id"]: fact for fact in context["facts"]}
    for sentence in draft["sentences"]:
        offered = set(context["allowed_words"])
        for claim_id in sentence["supporting_claim_ids"]:
            fact = facts[claim_id]
            for key in ("topic_words", "qualifier_words", "other_words", "direction_words"):
                offered.update(fact.get(key, []))
            offered.update(" ".join(fact["subject"]).split())
        plain = nv._PLACEHOLDER.sub("", sentence["text"]).lower()
        assert set(nv._WORD.findall(plain)) <= offered


# --- SAR and storage -------------------------------------------------------------------------


def test_sar_is_identical_with_and_without_the_narrative(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _connect(monkeypatch, _Narrator(_paysim_draft()))
    saved = _run(tmp_path / "ops.db")["persisted"]
    case = _sample_paysim_assessment()
    settings = Settings(_env_file=None, project_root=ROOT)
    rules = settings.load_yaml_config("typologies.yaml")
    patterns = detect_graph_patterns(case.subgraph, settings=settings, typologies_cfg=rules)

    def sar(investigation: dict[str, Any]) -> tuple[dict[str, Any], str]:
        built = build_structured_sar_report(
            investigation=investigation,
            assessment=case,
            pattern_report=patterns,
            typology_rules=rules,
        )
        return built.model_dump(mode="json"), render_sar_html(built)

    with_narrative, html = sar(saved)
    without, _ = sar({**saved, "narrative": None})
    for packet in (with_narrative, without):
        packet["header"] = {k: v for k, v in packet["header"].items() if "generated" not in k}
    assert with_narrative == without
    for sentence in saved["narrative"]["sentences"]:
        assert sentence["text"] not in html


def test_older_database_gains_the_column_without_changing_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    old_id = _run(db_path, provider=DeterministicLLMProvider())["investigation_id"]
    with sqlite3.connect(db_path) as conn:
        conn.execute("ALTER TABLE investigations DROP COLUMN narrative_json")
        columns = [row[1] for row in conn.execute("PRAGMA table_info(investigations)")]
        assert "narrative_json" not in columns
        query = f"SELECT {', '.join(columns)} FROM investigations"
        before = conn.execute(query).fetchall()

    initialize_database(db_path)
    initialize_database(db_path)
    with sqlite3.connect(db_path) as conn:
        after = [row[1] for row in conn.execute("PRAGMA table_info(investigations)")]
        assert set(after) - set(columns) == {"narrative_json"}
        assert conn.execute(query).fetchall() == before
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    loaded = InvestigationRepository(db_path).get_investigation(old_id)
    assert loaded is not None and loaded["narrative"] is None
    InvestigationDetailResponse.model_validate(loaded)
