"""Integration tests for SAR ReAct persistence against real SQLite databases."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import pytest

from agents.sar_react_agent import SarReActResult, run_sar_react_agent
from agents.verifier import compute_report_hash
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.enums import DatasetId, RiskTier
from storage.repositories import InvestigationRepository
from storage.sqlite_db import initialize_database, sqlite_session

RECORD = "ps_" + "a" * 64 + "_0000003_1234567890abcdef"
OTHER_RECORD = "ps_" + "b" * 64 + "_0000009_ffffffffffffffff"


def _settings(**overrides: Any) -> Settings:
    values = {"sar_agent_max_iterations": 4}
    values.update(overrides)
    return Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2], **values)


def _valid_report() -> dict[str, Any]:
    from agents.state import (
        EvidenceReference,
        GroundedClaim,
        InvestigationReport,
        RecommendedStepItem,
        SentenceClaimBinding,
        StructuredProposition,
        TypologyMappingItem,
    )

    proposition = StructuredProposition(
        subject_id=RECORD,
        predicate="HAS_RISK_SCORE",
        operator="==",
        value=90.0,
    )
    evidence = EvidenceReference(record_id=RECORD, source_path="risk_score", expected_value=90.0)
    claim = GroundedClaim(
        claim_id="c_risk",
        section="executive_summary",
        proposition=proposition,
        evidence_refs=[evidence],
        rendered_statement="Record has risk score 90.",
    )
    typology_claim = GroundedClaim(
        claim_id="c_typ",
        section="typology_mapping",
        proposition=proposition,
        evidence_refs=[evidence],
        rendered_statement="Record has risk score 90.",
    )
    next_claim = GroundedClaim(
        claim_id="c_next",
        section="recommended_next_steps",
        proposition=proposition,
        evidence_refs=[evidence],
        rendered_statement="Record has risk score 90.",
    )
    report = InvestigationReport(
        executive_summary="Grounded SAR draft.",
        summary_claims=[claim],
        typology_mapping=[
            TypologyMappingItem(
                typology_id="NO_TYPOLOGY_MATCH",
                typology_label="No configured typology matched",
                rationale="Record has risk score 90.",
                supporting_claim_ids=["c_risk"],
            )
        ],
        typology_claims=[typology_claim],
        recommended_next_steps=[
            RecommendedStepItem(
                action_code="MONITOR",
                instruction="Record has risk score 90.",
                supporting_claim_ids=["c_risk"],
            )
        ],
        next_step_claims=[next_claim],
        sentence_bindings=[
            SentenceClaimBinding(
                section="executive_summary",
                sentence_index=0,
                text="Record has risk score 90.",
                supporting_claim_ids=["c_risk"],
            )
        ],
        limitations_and_uncertainty="Dataset and pattern disclaimers apply.",
        benign_alternatives=["Possible legitimate transfer."],
        pattern_summary={"LAYERING": 0},
    )
    return report.model_dump(mode="json")


def _fake_assessment(risk_tier: str = "CRITICAL", *, model_run_id: str = "paysim_test_run") -> Any:
    return SimpleNamespace(
        record_id=RECORD,
        dataset_id=DatasetId.PAYSIM,
        risk_score=90.0,
        risk_tier=RiskTier(risk_tier),
        model_run_id=model_run_id,
        subgraph=object(),
    )


def _fake_rubric() -> Any:
    from agents.rubric_evaluator import SarQualityRubric

    return SarQualityRubric(
        cites_focal_record_and_score=1,
        separates_raw_evidence_from_narrative=1,
        includes_benign_alternatives=1,
        includes_mandatory_non_proof_disclaimer=1,
        zero_ground_truth_leakage=1,
        verifier_grounding_passed=1,
        evaluation_mode="deterministic_rubric",
        criterion_notes={"note": "test rubric"},
    )


def _react_result(
    *,
    final_report: dict[str, Any] | None,
    validated: bool,
    final_status: str = "completed",
    execution_trace: list[dict[str, Any]] | None = None,
    validation_result: dict[str, Any] | None = None,
    validation_binding: dict[str, Any] | None = None,
) -> SarReActResult:
    report_hash = compute_report_hash(final_report) if final_report is not None else None
    if validation_binding is None:
        validation_binding = {
            "source": "post_loop_validation",
            "report_hash": report_hash,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed" if validated else "failed",
            "passed": validated,
            "revalidation_required": False,
            "revalidation_reason": None,
        }
    if validation_result is not None:
        defaults = validation_binding if isinstance(validation_binding, dict) else {}
        enriched = dict(validation_result)
        enriched.setdefault("report_hash", defaults.get("report_hash", report_hash))
        enriched.setdefault("dataset_id", defaults.get("dataset_id", "paysim"))
        enriched.setdefault("record_id", defaults.get("record_id", RECORD))
        enriched.setdefault("validation_source", defaults.get("source") or "post_loop_validation")
        enriched.setdefault("validation_binding_verified", bool(defaults.get("passed", validated)))
        validation_result = enriched
    return SarReActResult(
        record_id=RECORD,
        dataset_id="paysim",
        final_report=final_report if validated else None,
        validation_result=validation_result,
        final_status=final_status,
        execution_trace=execution_trace or [],
        decision_summary="test decision",
        provider="fake_sar",
        requested_provider="fake_sar",
        model="fake-sar-model",
        prompt_tokens=10,
        completion_tokens=5,
        latency_ms=2.0,
        iterations=2,
        deterministic_fallback_used=False,
        fallback_reason=None,
        validated=validated,
        validation_binding=validation_binding,
    )


def _patch_react_wrapper(monkeypatch: Any, *, react_result: SarReActResult, assessment: Any | None = None) -> Any:
    import agents.aml_tools as aml_tools
    import agents.sar_react_agent as sar_module

    monkeypatch.setattr(sar_module, "run_sar_react_agent", lambda *args, **kwargs: react_result)
    monkeypatch.setattr(aml_tools, "create_llm_provider", lambda settings: object())
    fake_assessment = assessment or _fake_assessment()
    monkeypatch.setattr(aml_tools, "_score_case_with_track", lambda *args, **kwargs: fake_assessment)
    monkeypatch.setattr(
        aml_tools,
        "detect_graph_patterns",
        lambda *args, **kwargs: SimpleNamespace(pattern_counts={}, disclaimer="heuristic only"),
    )
    rubric = _fake_rubric()

    def fake_evaluate_sar_rubric(**kwargs: Any) -> Any:
        return rubric

    monkeypatch.setattr(aml_tools, "evaluate_sar_rubric", fake_evaluate_sar_rubric)
    return aml_tools


def _legacy_investigation_row(conn: sqlite3.Connection, investigation_id: str) -> None:
    now = "2025-01-01T00:00:00+00:00"
    conn.execute(
        """
        INSERT INTO investigations (
            investigation_id, dataset_id, record_id, model_run_id, execution_mode,
            status, grounding_verified, grounding_warnings_json, recommended_action,
            final_report_json, analyst_disposition, analyst_notes,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?);
        """,
        (
            investigation_id,
            "paysim",
            RECORD,
            "legacy_run",
            "deterministic_fallback",
            "COMPLETED",
            1,
            "[]",
            "MONITOR",
            "{}",
            now,
            now,
        ),
    )


def test_react_persistence_real_sqlite(monkeypatch: Any, tmp_path: Path) -> None:
    report = _valid_report()
    report["recommended_next_steps"][0]["action_code"] = "ESCALATE_STR_REVIEW"
    validation_result = {"passed": True, "warnings": [], "model_run_id": "run_persist", "grounding_passed": True}
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result=validation_result,
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": compute_report_hash(report),
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    aml_tools = _patch_react_wrapper(
        monkeypatch,
        react_result=react_result,
        assessment=_fake_assessment("CRITICAL", model_run_id="run_persist"),
    )
    db_path = tmp_path / "persist.db"
    settings = _settings(sqlite_db_path=db_path)
    initialize_database(db_path)
    repo = InvestigationRepository(db_path)
    repo.save_investigation(
        investigation_id="legacy_det_1",
        dataset_id=DatasetId.PAYSIM,
        record_id=RECORD,
        model_run_id="legacy_run",
        execution_mode="deterministic_fallback",
        status="COMPLETED",
        grounding_verified=True,
        grounding_warnings=[],
        recommended_action="MONITOR",
        final_report=report,
        traces=[
            {
                "agent_name": "legacy_agent",
                "iteration": 1,
                "input_digest": {},
                "output_payload": {},
                "latency_ms": 1.0,
            }
        ],
    )
    legacy_before = repo.get_investigation("legacy_det_1")

    payload = aml_tools.run_sar_investigation("paysim", RECORD, mode="react", settings=settings, persist=True)
    assert payload["persisted"] is True
    saved = repo.get_investigation(payload["investigation_id"])
    assert saved is not None
    assert saved["recommended_action"] == "ESCALATE_STR_REVIEW"
    assert saved["execution_mode"] == "llm"
    assert saved["status"] == "COMPLETED"
    assert saved["grounding_verified"] is True
    assert saved["final_report"] == report
    assert saved["traces"]
    assert saved["reflection_trace"]
    assert repo.get_investigation("legacy_det_1") == legacy_before

    disabled_db = tmp_path / "disabled.db"
    disabled_payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=_settings(sqlite_db_path=disabled_db), persist=False
    )
    assert disabled_payload["persisted"] is False
    assert not disabled_db.exists()


def test_react_forged_report_does_not_create_row(monkeypatch: Any, tmp_path: Path) -> None:
    report = _valid_report()
    db_path = tmp_path / "forged.db"
    aml_tools = _patch_react_wrapper(
        monkeypatch,
        react_result=_react_result(
            final_report=report,
            validated=True,
            validation_result={"passed": True, "warnings": []},
            validation_binding={
                "source": "post_loop_validation",
                "report_hash": "0" * 64,
                "dataset_id": "paysim",
                "record_id": RECORD,
                "outcome": "passed",
                "passed": True,
                "revalidation_required": False,
                "revalidation_reason": None,
            },
        ),
    )
    payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=_settings(sqlite_db_path=db_path), persist=True
    )
    assert payload["validated"] is False
    assert payload["final_report"] is None
    assert payload["persisted"] is False
    assert payload["persistence_error"] == "report_not_validated"
    assert not db_path.exists()


def test_react_persistence_error_propagation(monkeypatch: Any, tmp_path: Path) -> None:
    report = _valid_report()
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={"passed": True, "warnings": []},
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": compute_report_hash(report),
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    aml_tools = _patch_react_wrapper(monkeypatch, react_result=react_result)

    class _FailingRepo:
        def __init__(self, path: Path) -> None:
            self.path = path

        def save_investigation(self, **kwargs: Any) -> Any:
            raise RuntimeError("simulated database failure")

    monkeypatch.setattr(aml_tools, "InvestigationRepository", _FailingRepo)
    failed_payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=_settings(sqlite_db_path=tmp_path / "failing.db"), persist=True
    )
    assert failed_payload["persisted"] is False
    assert failed_payload["persistence_error"].startswith("persistence_failed:")
    assert failed_payload["investigation_id"].startswith("sar_react_paysim_")


def test_react_failed_validation_binding_not_persisted(monkeypatch: Any, tmp_path: Path) -> None:
    report = _valid_report()
    db_path = tmp_path / "failed_binding.db"
    aml_tools = _patch_react_wrapper(
        monkeypatch,
        react_result=_react_result(
            final_report=report,
            validated=False,
            final_status="validation_failed",
            validation_result={"passed": False, "warnings": ["bad"]},
            validation_binding={
                "source": "post_loop_validation",
                "report_hash": compute_report_hash(report),
                "dataset_id": "paysim",
                "record_id": RECORD,
                "outcome": "failed",
                "passed": False,
                "revalidation_required": True,
                "revalidation_reason": "no_matching_validation",
            },
        ),
    )
    payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=_settings(sqlite_db_path=db_path), persist=True
    )
    assert payload["validated"] is False
    assert payload["final_report"] is None
    assert payload["persisted"] is False
    assert payload["persistence_error"] == "report_not_validated"
    assert not db_path.exists()


def test_react_schema_migration_enables_persistence(monkeypatch: Any, tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # Create a legacy investigations table missing the nullable columns.
    with sqlite3.connect(db_path) as conn:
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
        _legacy_investigation_row(conn, "inv_legacy_react")
        conn.commit()

    initialize_database(db_path)

    with sqlite_session(db_path) as conn:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(investigations);")}
    assert {"pattern_agent_mode", "pattern_analysis_json", "pattern_agent_fallback_reason"} <= columns

    legacy_loaded = InvestigationRepository(db_path).get_investigation("inv_legacy_react")
    assert legacy_loaded is not None
    assert legacy_loaded["status"] == "COMPLETED"
    assert legacy_loaded["pattern_agent_mode"] is None

    report = _valid_report()
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={"passed": True, "warnings": []},
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": compute_report_hash(report),
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    aml_tools = _patch_react_wrapper(monkeypatch, react_result=react_result)
    settings = _settings(sqlite_db_path=db_path)
    payload = aml_tools.run_sar_investigation("paysim", RECORD, mode="react", settings=settings, persist=True)
    assert payload["persisted"] is True
    assert InvestigationRepository(db_path).get_investigation(payload["investigation_id"]) is not None
    assert InvestigationRepository(db_path).get_investigation("inv_legacy_react") is not None


def test_persist_helper_direct_hash_mismatch(monkeypatch: Any, tmp_path: Path) -> None:
    from agents.aml_tools import _persist_react_investigation

    report = _valid_report()
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={"passed": True, "warnings": []},
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": "0" * 64,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    db_path = tmp_path / "direct.db"
    persisted, error = _persist_react_investigation(
        settings=_settings(sqlite_db_path=db_path),
        dataset_id=DatasetId.PAYSIM,
        record_id=RECORD,
        investigation_id="sar_react_paysim_test_" + "a" * 32,
        model_run_id="run_direct",
        react_result=react_result,
        validated=True,
        recommended_action="MONITOR",
        grounding_warnings=[],
        traces=[],
    )
    assert persisted is False
    assert error == "validation_binding_hash_mismatch"
    assert not db_path.exists()


def test_persist_helper_direct_success_real_db(monkeypatch: Any, tmp_path: Path) -> None:
    from agents.aml_tools import _persist_react_investigation

    report = _valid_report()
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={"passed": True, "warnings": []},
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": compute_report_hash(report),
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    db_path = tmp_path / "direct_ok.db"
    investigation_id = "sar_react_paysim_test_" + uuid.uuid4().hex
    persisted, error = _persist_react_investigation(
        settings=_settings(sqlite_db_path=db_path),
        dataset_id=DatasetId.PAYSIM,
        record_id=RECORD,
        investigation_id=investigation_id,
        model_run_id="run_direct",
        react_result=react_result,
        validated=True,
        recommended_action="MONITOR",
        grounding_warnings=[],
        traces=[],
    )
    assert persisted is True
    assert error is None
    assert db_path.exists()
    assert InvestigationRepository(db_path).get_investigation(investigation_id) is not None


def test_react_fallback_persists_exactly_one_investigation_row(
    monkeypatch: Any, tmp_path: Path
) -> None:
    import agents.aml_tools as aml_tools
    import agents.sar_react_agent as sar_module

    report = _valid_report()
    report["recommended_next_steps"][0]["action_code"] = "ESCALATE_STR_REVIEW"
    db_path = tmp_path / "fallback_single_row.db"
    settings = _settings(sqlite_db_path=db_path)
    fake_assessment = _fake_assessment("CRITICAL", model_run_id="run_fallback")
    inner_id = "inv_paysim_inner_fake"
    captured: dict[str, Any] = {}

    def fake_run_investigation(assessment: Any, **kwargs: Any) -> dict[str, Any]:
        captured["persist"] = kwargs.get("persist")
        target_db = kwargs.get("db_path")
        if kwargs.get("persist", False) and target_db is not None:
            initialize_database(target_db)
            InvestigationRepository(target_db).save_investigation(
                investigation_id=inner_id,
                dataset_id=DatasetId.PAYSIM,
                record_id=RECORD,
                model_run_id="run_fallback",
                execution_mode="deterministic_fallback",
                status="COMPLETED",
                grounding_verified=True,
                grounding_warnings=[],
                recommended_action="ESCALATE_STR_REVIEW",
                final_report=report,
                traces=[
                    {
                        "agent_name": "inner_deterministic_agent",
                        "iteration": 1,
                        "input_digest": {},
                        "output_payload": {},
                        "latency_ms": 1.0,
                    }
                ],
            )
        return {
            "investigation_id": inner_id,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "execution_mode": "deterministic_fallback",
            "status": "COMPLETED",
            "grounding_verified": True,
            "grounding_warnings": [],
            "retry_count": 0,
            "recommended_action": "ESCALATE_STR_REVIEW",
            "reflection_trace": [],
            "final_report": report,
        }

    def fake_validate(
        dataset_id: str,
        record_id: str,
        report_arg: Any,
        *,
        settings: Any = None,
    ) -> dict[str, Any]:
        return {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report_arg),
            "passed": True,
            "warnings": [],
            "diagnostics": [],
            "verified_claim_ids": ["c_risk"],
            "grounding_passed": True,
        }

    provider = SimpleNamespace(
        provider_name="groq",
        model="openai/gpt-oss-120b",
        supports_tool_calling=True,
        is_available=lambda: False,
    )
    monkeypatch.setattr(aml_tools, "_score_case_with_track", lambda *args, **kwargs: fake_assessment)
    monkeypatch.setattr(
        aml_tools,
        "detect_graph_patterns",
        lambda *args, **kwargs: SimpleNamespace(pattern_counts={}, disclaimer="heuristic only"),
    )
    monkeypatch.setattr(aml_tools, "run_investigation", fake_run_investigation)
    monkeypatch.setattr(aml_tools, "evaluate_sar_rubric", lambda **kwargs: _fake_rubric())
    monkeypatch.setattr(aml_tools, "create_llm_provider", lambda settings: provider)
    monkeypatch.setattr(sar_module, "validate_investigation_report", fake_validate)

    payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="react", settings=settings, persist=True
    )
    assert captured["persist"] is False
    assert payload["final_status"] == "deterministic_fallback"
    assert payload["deterministic_fallback_used"] is True
    assert payload["validated"] is True
    assert payload["persisted"] is True
    assert payload["persistence_error"] is None
    assert payload["provider"] == "deterministic"
    assert payload["requested_provider"] == "groq"
    assert payload["requested_model"] == "openai/gpt-oss-120b"
    assert payload["final_report"] == report
    assert payload["validation_binding"]["passed"] is True
    assert payload["validation_binding"]["report_hash"] == compute_report_hash(report)

    repo = InvestigationRepository(db_path)
    with sqlite_session(db_path) as conn:
        investigation_ids = [
            row["investigation_id"]
            for row in conn.execute("SELECT investigation_id FROM investigations;")
        ]
        trace_rows = conn.execute(
            "SELECT investigation_id, step_order, agent_name FROM agent_execution_traces ORDER BY step_order;"
        ).fetchall()
    assert investigation_ids == [payload["investigation_id"]]
    assert inner_id not in investigation_ids
    assert len(trace_rows) == 1
    assert trace_rows[0]["investigation_id"] == payload["investigation_id"]
    assert trace_rows[0]["step_order"] == 1
    assert trace_rows[0]["agent_name"] == "deterministic_fallback"
    saved = repo.get_investigation(payload["investigation_id"])
    assert saved is not None
    assert saved["execution_mode"] == "deterministic_fallback"
    assert saved["final_report"] == report
    assert saved["traces"][0]["output_payload"]["report_hash"] == compute_report_hash(report)


def test_standalone_deterministic_investigation_still_persists(
    monkeypatch: Any, tmp_path: Path
) -> None:
    import agents.aml_tools as aml_tools

    report = _valid_report()
    db_path = tmp_path / "standalone_det.db"
    settings = _settings(sqlite_db_path=db_path)
    fake_assessment = _fake_assessment("CRITICAL", model_run_id="run_standalone")
    investigation_id = "inv_paysim_standalone_det"
    captured: dict[str, Any] = {}

    def fake_run_investigation(assessment: Any, **kwargs: Any) -> dict[str, Any]:
        captured["persist"] = kwargs.get("persist")
        target_db = kwargs.get("db_path")
        if kwargs.get("persist", False) and target_db is not None:
            initialize_database(target_db)
            InvestigationRepository(target_db).save_investigation(
                investigation_id=investigation_id,
                dataset_id=DatasetId.PAYSIM,
                record_id=RECORD,
                model_run_id="run_standalone",
                execution_mode="deterministic_fallback",
                status="COMPLETED",
                grounding_verified=True,
                grounding_warnings=[],
                recommended_action="ESCALATE_STR_REVIEW",
                final_report=report,
                traces=[
                    {
                        "agent_name": "deterministic_agent",
                        "iteration": 1,
                        "input_digest": {},
                        "output_payload": {},
                        "latency_ms": 1.0,
                    }
                ],
            )
        return {
            "investigation_id": investigation_id,
            "dataset_id": "paysim",
            "record_id": RECORD,
            "execution_mode": "deterministic_fallback",
            "status": "COMPLETED",
            "grounding_verified": True,
            "grounding_warnings": [],
            "retry_count": 0,
            "recommended_action": "ESCALATE_STR_REVIEW",
            "reflection_trace": [],
            "final_report": report,
        }

    monkeypatch.setattr(aml_tools, "_score_case_with_track", lambda *args, **kwargs: fake_assessment)
    monkeypatch.setattr(
        aml_tools,
        "detect_graph_patterns",
        lambda *args, **kwargs: SimpleNamespace(pattern_counts={}, disclaimer="heuristic only"),
    )
    monkeypatch.setattr(aml_tools, "run_investigation", fake_run_investigation)
    monkeypatch.setattr(aml_tools, "evaluate_sar_rubric", lambda **kwargs: _fake_rubric())

    payload = aml_tools.run_sar_investigation(
        "paysim", RECORD, mode="deterministic", settings=settings, persist=True
    )
    assert captured["persist"] is True
    assert payload["investigation_id"] == investigation_id
    repo = InvestigationRepository(db_path)
    saved = repo.get_investigation(investigation_id)
    assert saved is not None
    assert saved["execution_mode"] == "deterministic_fallback"
    assert saved["final_report"] == report
    assert [trace["investigation_id"] for trace in saved["traces"]] == [investigation_id]
    with sqlite_session(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM investigations;").fetchone()[0] == 1

    no_persist_db = tmp_path / "standalone_no_persist.db"
    aml_tools.run_sar_investigation(
        "paysim",
        RECORD,
        mode="deterministic",
        settings=_settings(sqlite_db_path=no_persist_db),
        persist=False,
    )
    assert captured["persist"] is False
    assert not no_persist_db.exists()


def test_tampered_react_report_cannot_be_persisted(tmp_path: Path) -> None:
    from agents.aml_tools import _persist_react_investigation

    original = _valid_report()
    tampered = _valid_report()
    tampered["executive_summary"] = "Tampered after validation."
    react_result = _react_result(
        final_report=tampered,
        validated=True,
        validation_result={"passed": True, "warnings": []},
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": compute_report_hash(original),
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    db_path = tmp_path / "tampered_report.db"
    persisted, error = _persist_react_investigation(
        settings=_settings(sqlite_db_path=db_path),
        dataset_id=DatasetId.PAYSIM,
        record_id=RECORD,
        investigation_id="sar_react_paysim_tampered_" + uuid.uuid4().hex,
        model_run_id="run_tampered",
        react_result=react_result,
        validated=True,
        recommended_action="MONITOR",
        grounding_warnings=[],
        traces=[],
    )
    assert persisted is False
    assert error == "validation_binding_hash_mismatch"
    assert not db_path.exists()


def test_failed_validation_cannot_persist_even_if_db_exists(tmp_path: Path) -> None:
    from agents.aml_tools import _persist_react_investigation

    report = _valid_report()
    react_result = _react_result(
        final_report=report,
        validated=False,
        final_status="validation_failed",
        validation_result={"passed": False, "warnings": ["validation failed"]},
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": compute_report_hash(report),
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "failed",
            "passed": False,
            "revalidation_required": True,
            "revalidation_reason": "no_matching_validation",
        },
    ).model_copy(update={"final_report": report})
    db_path = tmp_path / "failed_validation_existing.db"
    initialize_database(db_path)
    persisted, error = _persist_react_investigation(
        settings=_settings(sqlite_db_path=db_path),
        dataset_id=DatasetId.PAYSIM,
        record_id=RECORD,
        investigation_id="sar_react_paysim_failed_" + uuid.uuid4().hex,
        model_run_id="run_failed",
        react_result=react_result,
        validated=False,
        recommended_action="MONITOR",
        grounding_warnings=[],
        traces=[],
    )
    assert persisted is False
    assert error == "report_not_validated"
    with sqlite_session(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM investigations;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM agent_execution_traces;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM audit_logs;").fetchone()[0] == 0


def test_repeated_persistence_does_not_duplicate_investigation_or_traces(
    tmp_path: Path,
) -> None:
    from agents.aml_tools import _persist_react_investigation

    report = _valid_report()
    react_result = _react_result(
        final_report=report,
        validated=True,
        validation_result={"passed": True, "warnings": []},
        validation_binding={
            "source": "post_loop_validation",
            "report_hash": compute_report_hash(report),
            "dataset_id": "paysim",
            "record_id": RECORD,
            "outcome": "passed",
            "passed": True,
            "revalidation_required": False,
            "revalidation_reason": None,
        },
    )
    db_path = tmp_path / "repeat_persist.db"
    settings = _settings(sqlite_db_path=db_path)
    investigation_id = "sar_react_paysim_repeat_" + uuid.uuid4().hex
    traces = [
        {
            "agent_name": "sar_react_agent",
            "iteration": 1,
            "input_digest": {},
            "output_payload": {"report_hash": compute_report_hash(report)},
            "latency_ms": 1.0,
            "token_usage": None,
        },
        {
            "agent_name": "post_loop_validation",
            "iteration": 2,
            "input_digest": {},
            "output_payload": {"passed": True},
            "latency_ms": 0.5,
            "token_usage": None,
        },
    ]
    for _ in range(2):
        persisted, error = _persist_react_investigation(
            settings=settings,
            dataset_id=DatasetId.PAYSIM,
            record_id=RECORD,
            investigation_id=investigation_id,
            model_run_id="run_repeat",
            react_result=react_result,
            validated=True,
            recommended_action="MONITOR",
            grounding_warnings=[],
            traces=traces,
        )
        assert persisted is True
        assert error is None

    repo = InvestigationRepository(db_path)
    saved = repo.get_investigation(investigation_id)
    assert saved is not None
    assert [trace["step_order"] for trace in saved["traces"]] == [1, 2]
    assert all(trace["investigation_id"] == investigation_id for trace in saved["traces"])

    # A different investigation_id must get its own single completion event.
    other_id = "sar_react_paysim_repeat_other_" + uuid.uuid4().hex
    persisted, error = _persist_react_investigation(
        settings=settings,
        dataset_id=DatasetId.PAYSIM,
        record_id=RECORD,
        investigation_id=other_id,
        model_run_id="run_repeat",
        react_result=react_result,
        validated=True,
        recommended_action="MONITOR",
        grounding_warnings=[],
        traces=traces,
    )
    assert persisted is True
    assert error is None

    # Analyst disposition events must stay append-only and unaffected.
    updated = repo.update_analyst_disposition(
        investigation_id,
        disposition="CONFIRMED_SUSPICIOUS",
        notes="Regression check for audit idempotency",
        actor="analyst_test",
    )
    assert updated is not None

    with sqlite_session(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM investigations;").fetchone()[0] == 2
        # Two traces per investigation, replaced in place on the repeated save.
        assert conn.execute("SELECT COUNT(*) FROM agent_execution_traces;").fetchone()[0] == 4
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM agent_execution_traces WHERE investigation_id = ?;",
                (investigation_id,),
            ).fetchone()[0]
            == 2
        )
        assert (
            conn.execute(
                """SELECT COUNT(*) FROM audit_logs
                   WHERE action = 'investigation_completed' AND investigation_id = ?;""",
                (investigation_id,),
            ).fetchone()[0]
            == 1
        )
        assert (
            conn.execute(
                """SELECT COUNT(*) FROM audit_logs
                   WHERE action = 'investigation_completed' AND investigation_id = ?;""",
                (other_id,),
            ).fetchone()[0]
            == 1
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE action = 'investigation_completed';"
            ).fetchone()[0]
            == 2
        )
        assert (
            conn.execute(
                """SELECT COUNT(*) FROM audit_logs
                   WHERE action = 'analyst_disposition_updated' AND investigation_id = ?;""",
                (investigation_id,),
            ).fetchone()[0]
            == 1
        )
