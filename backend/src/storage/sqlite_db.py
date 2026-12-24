"""SQLite WAL-mode operational, case, audit, and isolated evaluation-label schema."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from core.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS datasets_registry (
    dataset_id          TEXT PRIMARY KEY,
    graph_ontology      TEXT NOT NULL,
    file_sha256         TEXT NOT NULL,
    file_checksums_json TEXT NOT NULL,
    raw_record_count    INTEGER NOT NULL,
    train_cutoff        INTEGER NOT NULL,
    val_cutoff          INTEGER NOT NULL,
    proxy_caveat        TEXT NOT NULL,
    ingested_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scored_records (
    dataset_id              TEXT NOT NULL,
    record_id               TEXT NOT NULL,
    split                   TEXT NOT NULL,
    temporal_index          INTEGER NOT NULL,
    entity_focus_label      TEXT NOT NULL,
    model_run_id            TEXT NOT NULL,
    feature_track           TEXT NOT NULL,
    feature_source_track    TEXT,
    raw_probability         REAL NOT NULL,
    calibrated_probability  REAL NOT NULL,
    risk_score              REAL NOT NULL,
    risk_tier               TEXT NOT NULL,
    graph_contrib_ratio     REAL NOT NULL,
    shap_summary_json       TEXT NOT NULL,
    scored_at               TEXT NOT NULL,
    PRIMARY KEY (dataset_id, record_id, model_run_id)
);
CREATE INDEX IF NOT EXISTS idx_scored_queue
    ON scored_records (dataset_id, risk_score DESC, split, risk_tier);

-- Dedicated ground-truth table accessed ONLY by EvaluationLabelRepository.
-- Operational scoring, case endpoints, and LangGraph agents have zero access to this table.
CREATE TABLE IF NOT EXISTS evaluation_labels (
    dataset_id              TEXT NOT NULL,
    record_id               TEXT NOT NULL,
    split                   TEXT NOT NULL,
    proxy_ground_truth      TEXT NOT NULL,
    label_source            TEXT NOT NULL,
    created_at              TEXT NOT NULL,
    PRIMARY KEY (dataset_id, record_id)
);
CREATE INDEX IF NOT EXISTS idx_eval_labels_split
    ON evaluation_labels (dataset_id, split, proxy_ground_truth);

CREATE TABLE IF NOT EXISTS investigations (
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
    pattern_agent_mode      TEXT,
    pattern_analysis_json   TEXT,
    pattern_agent_fallback_reason TEXT,
    requested_provider      TEXT,
    actual_provider         TEXT,
    deterministic_fallback_used INTEGER,
    narrative_json          TEXT,
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inv_record
    ON investigations (dataset_id, record_id, created_at DESC);

CREATE TABLE IF NOT EXISTS agent_execution_traces (
    trace_id            TEXT PRIMARY KEY,
    investigation_id    TEXT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    step_order          INTEGER NOT NULL,
    agent_name          TEXT NOT NULL,
    iteration           INTEGER NOT NULL DEFAULT 1,
    input_digest_json   TEXT NOT NULL,
    output_payload_json TEXT NOT NULL,
    latency_ms          REAL NOT NULL,
    token_usage_json    TEXT,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    event_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    actor            TEXT NOT NULL,
    action           TEXT NOT NULL,
    dataset_id       TEXT,
    record_id        TEXT,
    investigation_id TEXT,
    details_json     TEXT NOT NULL,
    created_at       TEXT NOT NULL
);
"""


def connect_sqlite(db_path: Path) -> sqlite3.Connection:
    """Create a configured SQLite connection with WAL mode and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def sqlite_session(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a transactional SQLite connection."""
    conn = connect_sqlite(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Nullable columns added after the first investigations schema. Existing databases keep
# their rows; `initialize_database` adds missing columns in place.
INVESTIGATION_COLUMN_MIGRATIONS: dict[str, str] = {
    "pattern_agent_mode": "TEXT",
    "pattern_analysis_json": "TEXT",
    "pattern_agent_fallback_reason": "TEXT",
    "requested_provider": "TEXT",
    "actual_provider": "TEXT",
    "deterministic_fallback_used": "INTEGER",
    "narrative_json": "TEXT",
}


SCORED_RECORD_COLUMN_MIGRATIONS: dict[str, str] = {
    "feature_source_track": "TEXT",
}


def _migrate_scored_records_table(conn: sqlite3.Connection) -> None:
    """Add newer nullable provenance columns to a pre-existing scored_records table."""
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(scored_records);")}
    for column, column_type in SCORED_RECORD_COLUMN_MIGRATIONS.items():
        if column not in existing:
            logger.warning("Database migration: adding column scored_records.%s", column)
            conn.execute(f"ALTER TABLE scored_records ADD COLUMN {column} {column_type};")


def _migrate_investigations_table(conn: sqlite3.Connection) -> None:
    """Add newer nullable investigation columns to a pre-existing table."""
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(investigations);")}
    for column, column_type in INVESTIGATION_COLUMN_MIGRATIONS.items():
        if column not in existing:
            logger.warning("Database migration: adding column investigations.%s", column)
            conn.execute(f"ALTER TABLE investigations ADD COLUMN {column} {column_type};")


def initialize_database(db_path: Path) -> None:
    """Create all operational, audit, and isolated evaluation-label tables if absent."""
    with sqlite_session(db_path) as conn:
        conn.executescript(SCHEMA_DDL)
        _migrate_scored_records_table(conn)
        _migrate_investigations_table(conn)


def pending_migrations(db_path: Path) -> list[str]:
    """List `table.column` entries an existing database still lacks. Reads only."""
    if not db_path.exists():
        return []
    missing: list[str] = []
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    try:
        for table, columns in (
            ("scored_records", SCORED_RECORD_COLUMN_MIGRATIONS),
            ("investigations", INVESTIGATION_COLUMN_MIGRATIONS),
        ):
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table});")}
            if existing:
                missing.extend(f"{table}.{column}" for column in columns if column not in existing)
    finally:
        conn.close()
    return missing


def prepare_database(db_path: Path, *, auto_migrate: bool) -> None:
    """Create missing tables; add columns to an existing database only when that is allowed."""
    missing = pending_migrations(db_path)
    if missing and not auto_migrate:
        raise ConfigurationError(
            "The database needs a migration, and DB_AUTO_MIGRATE is false. Back it up with "
            "`python scripts/backup_database.py`, then start once with DB_AUTO_MIGRATE=true. "
            f"Missing columns: {', '.join(missing)}."
        )
    initialize_database(db_path)
