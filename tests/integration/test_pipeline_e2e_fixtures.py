"""Phase 06 end-to-end fixture pipeline test from raw CSVs through API SAR PDF export."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

import run_batch_scoring
import run_ingestion
import run_training
from api.main import create_app
from core.config import Settings
from features.elliptic_features import build_elliptic_feature_matrices
from features.paysim_features import build_paysim_feature_matrices
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture


def test_e2e_fixtures_through_fastapi_and_sar_pdf_export(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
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
            str(art_dir),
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
            "test",
            "--processed-dir",
            str(proc_dir),
            "--artifacts-dir",
            str(art_dir),
            "--db-path",
            str(db_path),
        ]
    ) == 0

    settings = Settings(
        _env_file=None,
        project_root=Path(__file__).resolve().parents[2],
        data_raw_dir=raw_dir,
        data_processed_dir=proc_dir,
        data_artifacts_dir=art_dir,
        data_reports_dir=art_dir / "reports",
        sqlite_db_path=db_path,
        mlflow_tracking_uri=tracking_uri,
        paysim_raw_filename=ps_csv.name,
        neo4j_user=None,
        neo4j_password=None,
    )

    with TestClient(create_app(settings)) as client:
        for ds in ("paysim", "elliptic"):
            alerts = client.get(f"/api/v1/alerts?dataset_id={ds}&split=test&page=1&page_size=3").json()["items"]
            assert alerts
            rid = alerts[0]["record_id"]

            inv = client.post(
                f"/api/v1/investigations/{ds}/{rid}/run",
                json={"mode": "deterministic"},
            ).json()
            inv_id = inv["investigation_id"]
            assert inv["grounding_verified"] is True

            pdf_resp = client.get(f"/api/v1/reports/{inv_id}/export?format=pdf")
            assert pdf_resp.status_code == 200
            assert pdf_resp.content.startswith(b"%PDF-")
            with pymupdf.open(stream=pdf_resp.content, filetype="pdf") as doc:
                text = "\n".join(p.get_text() for p in doc)
            assert inv_id in text
            assert "Mandatory" in text or "MANDATORY NON-PROOF DISCLAIMER" in text
