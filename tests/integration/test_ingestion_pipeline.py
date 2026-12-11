"""Phase 02 offline integration tests for end-to-end ingestion CLI, SQLite isolation, and notebooks."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

import run_ingestion
from domain.adapters import AdapterRegistry
from domain.enums import DatasetId
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture
from storage.repositories import AuditLogRepository, DatasetRegistryRepository, EvaluationLabelRepository
from storage.sqlite_db import connect_sqlite


def test_cli_ingestion_pipeline_offline_skip_neo4j(tmp_path: Path, capsys) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    db_path = tmp_path / "db" / "aml_ops.db"

    ps_csv = generate_paysim_fixture(raw_dir / "paysim", seed=42, num_rows=80)
    generate_elliptic_fixture(raw_dir / "elliptic", seed=42, num_nodes=60)

    exit_code = run_ingestion.main(
        [
            "--dataset",
            "all",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(proc_dir),
            "--db-path",
            str(db_path),
            "--paysim-filename",
            ps_csv.name,
            "--skip-neo4j",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["datasets"]["paysim"]["raw_record_count"] == 80
    assert summary["datasets"]["elliptic"]["node_count"] == 60
    assert summary["neo4j"] is None

    # Registry & Audit verification
    reg_repo = DatasetRegistryRepository(db_path)
    registered = reg_repo.list_datasets()
    assert [r["dataset_id"] for r in registered] == ["elliptic", "paysim"]

    events = AuditLogRepository(db_path).list_events()
    assert len(events) == 2

    # Verify SQLite isolation: evaluation_labels populated while scored_records remains empty & label-free
    conn = connect_sqlite(db_path)
    try:
        conn.row_factory = sqlite3.Row
        scored_cols = {row["name"] for row in conn.execute("PRAGMA table_info(scored_records);").fetchall()}
        assert "proxy_ground_truth" not in scored_cols
        assert conn.execute("SELECT COUNT(*) FROM scored_records;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM evaluation_labels;").fetchone()[0] == 140
    finally:
        conn.close()

    eval_repo = EvaluationLabelRepository(db_path)
    el_counts = eval_repo.count_by_split_and_label(DatasetId.ELLIPTIC)
    total_unknown = sum(split_map.get("unknown", 0) for split_map in el_counts.values())
    assert total_unknown > 0


def test_adapter_registry_binds_paysim_and_elliptic_separately(tmp_path: Path) -> None:
    registry = AdapterRegistry()
    ps_adapter = PaySimAdapter(
        paysim_dir=tmp_path / "raw" / "paysim",
        processed_dir=tmp_path / "proc" / "paysim",
    )
    el_adapter = EllipticAdapter(
        elliptic_dir=tmp_path / "raw" / "elliptic",
        processed_dir=tmp_path / "proc" / "elliptic",
    )
    registry.register(ps_adapter)
    registry.register(el_adapter)

    assert set(registry.registered_datasets()) == {DatasetId.PAYSIM, DatasetId.ELLIPTIC}
    assert registry.get(DatasetId.PAYSIM) is ps_adapter
    assert registry.get(DatasetId.ELLIPTIC) is el_adapter
