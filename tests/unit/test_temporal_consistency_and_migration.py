"""Phase C1.6 tests: temporal consistency check and scored_records migration regression."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from core.exceptions import TemporalConsistencyError
from domain.contracts import (
    EllipticFlowEdge,
    EllipticTxGraphPayload,
    EllipticTxNode,
    PaySimAccountGraphPayload,
    PaySimAccountNode,
    PaySimTransferEdge,
)
from domain.enums import DatasetId, PaySimTxType
from ml.scoring import assert_temporal_consistency
from storage.sqlite_db import connect_sqlite, initialize_database

_SHA = "a" * 64
_FOCAL_RID = f"ps_{_SHA}_0000003_1234567890abcdef"
_SECOND_RID = f"ps_{_SHA}_0000001_0000000000000001"


def _paysim_payload(focal_step: int, *, include_focal: bool = True) -> PaySimAccountGraphPayload:
    edges = [
        PaySimTransferEdge(
            record_id=_SECOND_RID,
            source_row_index=1,
            file_sha256=_SHA,
            source_account="C100",
            target_account="C200",
            step=600,
            tx_type=PaySimTxType.CASH_OUT,
            amount=5.0,
            is_focal_record=False,
        )
    ]
    if include_focal:
        edges.append(
            PaySimTransferEdge(
                record_id=_FOCAL_RID,
                source_row_index=3,
                file_sha256=_SHA,
                source_account="C100",
                target_account="C200",
                step=focal_step,
                tx_type=PaySimTxType.TRANSFER,
                amount=10.0,
                is_focal_record=True,
            )
        )
    return PaySimAccountGraphPayload(
        focal_record_id=_FOCAL_RID,
        hop_depth=1,
        nodes=[
            PaySimAccountNode(
                account_id="C100",
                account_prefix="C",
                in_degree_window=0,
                out_degree_window=1,
                total_sent_window=10.0,
                total_received_window=0.0,
            ),
            PaySimAccountNode(
                account_id="C200",
                account_prefix="C",
                in_degree_window=1,
                out_degree_window=0,
                total_sent_window=0.0,
                total_received_window=10.0,
            ),
        ],
        edges=edges,
    )


def _elliptic_payload(focal_step: int, *, include_focal: bool = True) -> EllipticTxGraphPayload:
    nodes = [
        EllipticTxNode(
            tx_id="tx_prev",
            time_step=40,
            in_degree=0,
            out_degree=1,
            local_pagerank=0.5,
            is_focal_record=False,
        )
    ]
    if include_focal:
        nodes.append(
            EllipticTxNode(
                tx_id="tx_focal",
                time_step=focal_step,
                in_degree=1,
                out_degree=0,
                local_pagerank=0.5,
                is_focal_record=True,
            )
        )
    return EllipticTxGraphPayload(
        focal_record_id="tx_focal",
        hop_depth=1,
        nodes=nodes,
        edges=[
            EllipticFlowEdge(
                edge_id="tx_prev->tx_focal",
                source_tx_id="tx_prev",
                target_tx_id="tx_focal",
                source_time_step=40,
                target_time_step=focal_step,
                is_cross_step=(40 != focal_step),
            )
        ],
    )


def test_temporal_consistency_passes_when_timesteps_match() -> None:
    assert_temporal_consistency(DatasetId.PAYSIM, _paysim_payload(610), 610)
    assert_temporal_consistency(DatasetId.ELLIPTIC, _elliptic_payload(42), 42)


def test_temporal_consistency_rejects_paysim_focal_step_mismatch() -> None:
    with pytest.raises(TemporalConsistencyError, match="temporal_index"):
        assert_temporal_consistency(DatasetId.PAYSIM, _paysim_payload(611), 610)


def test_temporal_consistency_rejects_elliptic_focal_step_mismatch() -> None:
    with pytest.raises(TemporalConsistencyError, match="temporal_index"):
        assert_temporal_consistency(DatasetId.ELLIPTIC, _elliptic_payload(43), 42)


def test_temporal_consistency_rejects_missing_focal_frames() -> None:
    with pytest.raises(TemporalConsistencyError, match="focal transfer edge"):
        assert_temporal_consistency(DatasetId.PAYSIM, _paysim_payload(610, include_focal=False), 610)
    with pytest.raises(TemporalConsistencyError, match="focal transaction node"):
        assert_temporal_consistency(DatasetId.ELLIPTIC, _elliptic_payload(42, include_focal=False), 42)


def _columns(db_path: Path, table: str) -> dict[str, str]:
    conn = connect_sqlite(db_path)
    try:
        return {row["name"]: row["type"] for row in conn.execute(f"PRAGMA table_info({table});")}
    finally:
        conn.close()


def _insert_legacy_scored_record(db_path: Path, record_id: str) -> None:
    """Insert a scored_records row using the pre-C1.5 column set (no feature_source_track)."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO scored_records (
                dataset_id, record_id, split, temporal_index, entity_focus_label,
                model_run_id, feature_track, raw_probability, calibrated_probability,
                risk_score, risk_tier, graph_contrib_ratio, shap_summary_json, scored_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "paysim",
                record_id,
                "test",
                610,
                "TRANSFER C1 -> C2 @ step 610",
                "paysim_pre_tx_causal_xgboost_legacy",
                "paysim_pre_tx_causal",
                0.7,
                0.65,
                65.0,
                "HIGH",
                0.3,
                json.dumps([]),
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _insert_investigation_record(db_path: Path, investigation_id: str) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO investigations (
                investigation_id, dataset_id, record_id, model_run_id, execution_mode,
                status, grounding_verified, grounding_warnings_json, recommended_action,
                final_report_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                investigation_id,
                "paysim",
                _FOCAL_RID,
                "paysim_pre_tx_causal_xgboost_legacy",
                "deterministic_fallback",
                "COMPLETED",
                1,
                "[]",
                "MONITOR",
                json.dumps({"executive_summary": "legacy row"}),
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_migration_fresh_database_has_feature_source_track(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh.db"
    initialize_database(db_path)
    cols = _columns(db_path, "scored_records")
    assert "feature_source_track" in cols
    assert cols["feature_source_track"] == "TEXT"
    conn = connect_sqlite(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) AS c FROM scored_records;").fetchone()["c"] == 0
    finally:
        conn.close()


def test_migration_existing_database_keeps_rows_and_legacy_null(tmp_path: Path) -> None:
    db_path = tmp_path / "existing.db"
    initialize_database(db_path)
    _insert_investigation_record(db_path, "inv_legacy_0001")
    # Simulate a pre-C1.5 database: remove the new column, then add a legacy scored row.
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("ALTER TABLE scored_records DROP COLUMN feature_source_track;")
        conn.commit()
    finally:
        conn.close()
    assert "feature_source_track" not in _columns(db_path, "scored_records")
    _insert_legacy_scored_record(db_path, _FOCAL_RID)

    initialize_database(db_path)

    cols = _columns(db_path, "scored_records")
    assert "feature_source_track" in cols
    conn = connect_sqlite(db_path)
    try:
        scored = conn.execute(
            "SELECT * FROM scored_records WHERE record_id = ?;", (_FOCAL_RID,)
        ).fetchone()
        assert scored is not None
        assert scored["feature_source_track"] is None
        assert scored["feature_track"] == "paysim_pre_tx_causal"
        assert float(scored["risk_score"]) == 65.0
        inv = conn.execute(
            "SELECT * FROM investigations WHERE investigation_id = ?;", ("inv_legacy_0001",)
        ).fetchone()
        assert inv is not None
        assert inv["record_id"] == _FOCAL_RID
        assert inv["status"] == "COMPLETED"
        assert json.loads(inv["final_report_json"]) == {"executive_summary": "legacy row"}
    finally:
        conn.close()


def test_migration_repeated_initialization_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "repeat.db"
    initialize_database(db_path)
    _insert_investigation_record(db_path, "inv_repeat_0001")
    _insert_legacy_scored_record(db_path, _FOCAL_RID)

    for _ in range(3):
        initialize_database(db_path)

    cols = _columns(db_path, "scored_records")
    assert list(cols).count("feature_source_track") == 1
    conn = connect_sqlite(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) AS c FROM scored_records;").fetchone()["c"] == 1
        assert conn.execute("SELECT COUNT(*) AS c FROM investigations;").fetchone()["c"] == 1
        row = conn.execute("SELECT feature_source_track FROM scored_records;").fetchone()
        assert row["feature_source_track"] is None
    finally:
        conn.close()
