"""Guards added after the final audit: case lock, migration switch, stale decisions, backup."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agents.planner_copilot import _bind_step_args
from api.main import create_app
from core.config import Settings
from core.exceptions import ConfigurationError, StaleInvestigationError
from domain.enums import DatasetId
from scripts.backup_database import backup_database
from storage.repositories import InvestigationRepository
from storage.sqlite_db import (
    initialize_database,
    pending_migrations,
    prepare_database,
    sqlite_session,
)


def _insert_investigation(db_path: Path) -> None:
    with sqlite_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO investigations (
                investigation_id, dataset_id, record_id, model_run_id, execution_mode, status,
                grounding_verified, grounding_warnings_json, recommended_action,
                final_report_json, created_at, updated_at
            ) VALUES ('inv_1', 'paysim', 'ps_1', 'run', 'deterministic_fallback', 'COMPLETED',
                      1, '[]', 'MONITOR', '{}', 't0', 't0');
            """
        )


def _drop_column(db_path: Path) -> None:
    with sqlite_session(db_path) as conn:
        conn.execute("ALTER TABLE investigations DROP COLUMN narrative_json;")


@pytest.mark.parametrize("tool", ["get_shap_explanation", "run_sar_investigation"])
def test_llm_plan_cannot_switch_case(tool: str) -> None:
    bound = _bind_step_args(
        tool,
        {"dataset_id": "elliptic", "record_id": "other", "unknown": 1},
        dataset_id=DatasetId.PAYSIM,
        record_id="ps_1",
    )
    assert bound["dataset_id"] == "paysim"
    assert bound["record_id"] == "ps_1"
    assert "unknown" not in bound


@pytest.mark.parametrize(
    ("planned", "requested", "expected"),
    [
        ("auto", "deterministic", "deterministic"),
        ("react", "auto", "auto"),
        (None, "deterministic", "deterministic"),
        ("deterministic", "auto", "deterministic"),
    ],
)
def test_llm_plan_cannot_escalate_mode(planned: str | None, requested: str, expected: str) -> None:
    bound = _bind_step_args(
        "run_sar_investigation",
        {} if planned is None else {"mode": planned},
        dataset_id=DatasetId.PAYSIM,
        record_id="ps_1",
        mode=requested,
    )
    assert bound["mode"] == expected


def test_old_database_is_left_alone_until_migration_is_allowed(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    initialize_database(db_path)
    _insert_investigation(db_path)
    _drop_column(db_path)
    assert pending_migrations(db_path) == ["investigations.narrative_json"]

    with pytest.raises(ConfigurationError, match="DB_AUTO_MIGRATE"):
        prepare_database(db_path, auto_migrate=False)
    assert pending_migrations(db_path) == ["investigations.narrative_json"]

    prepare_database(db_path, auto_migrate=True)
    assert pending_migrations(db_path) == []
    assert InvestigationRepository(db_path).get_investigation("inv_1") is not None


def test_api_refuses_to_start_on_unmigrated_database(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    initialize_database(db_path)
    _drop_column(db_path)
    settings = Settings(_env_file=None, sqlite_db_path=db_path)
    with pytest.raises(ConfigurationError, match="narrative_json"), TestClient(create_app(settings)):
        pass


def test_new_database_is_created_without_the_switch(tmp_path: Path) -> None:
    db_path = tmp_path / "new.db"
    prepare_database(db_path, auto_migrate=False)
    assert db_path.exists()
    assert pending_migrations(db_path) == []


def test_stale_decision_is_rejected_and_not_logged(tmp_path: Path) -> None:
    db_path = tmp_path / "ops.db"
    initialize_database(db_path)
    _insert_investigation(db_path)
    repo = InvestigationRepository(db_path)

    saved = repo.update_analyst_disposition(
        "inv_1", disposition="ESCALATED", actor="first", expected_updated_at="t0"
    )
    assert saved is not None
    with pytest.raises(StaleInvestigationError):
        repo.update_analyst_disposition(
            "inv_1", disposition="FALSE_POSITIVE", actor="second", expected_updated_at="t0"
        )
    current = repo.get_investigation("inv_1")
    assert current is not None
    assert current["analyst_disposition"] == "ESCALATED"
    with sqlite_session(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM audit_logs;").fetchone()[0] == 1


def test_api_answers_409_for_a_stale_decision(tmp_path: Path) -> None:
    db_path = tmp_path / "ops.db"
    initialize_database(db_path)
    _insert_investigation(db_path)
    with TestClient(create_app(Settings(_env_file=None, sqlite_db_path=db_path))) as client:
        resp = client.patch(
            "/api/v1/investigations/inv_1/disposition",
            json={"disposition": "ESCALATED", "expected_updated_at": "older"},
        )
    assert resp.status_code == 409


def test_backup_is_complete_and_keeps_the_source(tmp_path: Path) -> None:
    db_path = tmp_path / "ops.db"
    initialize_database(db_path)
    _insert_investigation(db_path)
    dest = tmp_path / "backups"
    unrelated = dest / "ops_important.db"
    dest.mkdir()
    unrelated.write_text("keep me")

    first = backup_database(db_path, dest)
    second = backup_database(db_path, dest, keep=1)

    assert not first.exists()
    assert unrelated.exists()
    conn = sqlite3.connect(second)
    try:
        assert conn.execute("SELECT COUNT(*) FROM investigations;").fetchone()[0] == 1
    finally:
        conn.close()
    assert InvestigationRepository(db_path).get_investigation("inv_1") is not None
