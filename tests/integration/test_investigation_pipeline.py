"""Phase 05 offline E2E pipeline integration test: ingest -> features -> train -> score -> 4-agent investigation."""

from __future__ import annotations

from pathlib import Path

import run_batch_scoring
import run_ingestion
import run_training
from agents.graph import run_investigation
from agents.state import CANONICAL_AGENT_NAMES
from core.config import Settings
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from domain.enums import DatasetId
from features.elliptic_features import build_elliptic_feature_matrices
from features.paysim_features import build_paysim_feature_matrices
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture
from storage.repositories import InvestigationRepository, ScoreRepository


def test_phase05_end_to_end_investigation_from_scored_records(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    db_path = tmp_path / "db" / "aml_ops.db"
    mlflow_db = tmp_path / "db" / "mlflow.db"
    mlflow_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{mlflow_db.as_posix()}"

    ps_csv = generate_paysim_fixture(raw_dir / "paysim", seed=42, num_rows=240)
    generate_elliptic_fixture(raw_dir / "elliptic", seed=42, num_nodes=130)

    assert run_ingestion.main(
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
    ) == 0

    build_paysim_feature_matrices(proc_dir / "paysim")
    build_elliptic_feature_matrices(proc_dir / "elliptic")

    assert run_training.main(
        [
            "--dataset",
            "all",
            "--processed-dir",
            str(proc_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--tracking-uri",
            tracking_uri,
            "--n-estimators",
            "15",
        ]
    ) == 0

    assert run_batch_scoring.main(
        [
            "--dataset",
            "all",
            "--splits",
            "val",
            "test",
            "--processed-dir",
            str(proc_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--db-path",
            str(db_path),
        ]
    ) == 0

    score_repo = ScoreRepository(db_path)
    ps_alerts, _ = score_repo.list_alerts(DatasetId.PAYSIM, split="test", page=1, page_size=5)
    el_alerts, _ = score_repo.list_alerts(DatasetId.ELLIPTIC, split="test", page=1, page_size=5)
    assert ps_alerts and el_alerts

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    ps_adapter = PaySimAdapter(
        settings=settings,
        paysim_dir=raw_dir / "paysim",
        processed_dir=proc_dir / "paysim",
        artifacts_dir=artifacts_dir,
    )
    el_adapter = EllipticAdapter(
        settings=settings,
        elliptic_dir=raw_dir / "elliptic",
        processed_dir=proc_dir / "elliptic",
        artifacts_dir=artifacts_dir,
    )

    ps_assessment = ps_adapter.score_and_explain(ps_alerts[0]["record_id"], feature_track="paysim_pre_tx_causal")
    el_assessment = el_adapter.score_and_explain(el_alerts[0]["record_id"], feature_track="elliptic_full_causal")

    ps_inv = run_investigation(ps_assessment, settings=settings, db_path=db_path, persist=True)
    el_inv = run_investigation(el_assessment, settings=settings, db_path=db_path, persist=True)

    assert ps_inv["grounding_verified"] is True
    assert el_inv["grounding_verified"] is True
    assert {t["agent_name"] for t in ps_inv["traces"]} == set(CANONICAL_AGENT_NAMES)
    assert {t["agent_name"] for t in el_inv["traces"]} == set(CANONICAL_AGENT_NAMES)

    inv_repo = InvestigationRepository(db_path)
    listed = inv_repo.list_investigations()
    assert len(listed) == 2
