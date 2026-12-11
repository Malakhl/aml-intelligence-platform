"""Phase 04 offline end-to-end integration test: ingest -> features -> train/MLflow -> score/SHAP."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import mlflow
import pandas as pd

import run_batch_scoring
import run_ingestion
import run_training
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from domain.contracts import CanonicalRiskAssessment
from domain.enums import DatasetId
from features.elliptic_features import build_elliptic_feature_matrices
from features.paysim_features import build_paysim_feature_matrices
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture
from ml.trainer import load_trained_bundle
from storage.repositories import ScoreRepository
from storage.sqlite_db import connect_sqlite


def test_phase04_end_to_end_training_mlflow_scoring_and_isolation(tmp_path: Path, capsys) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    db_path = tmp_path / "db" / "aml_ops.db"
    mlflow_db = tmp_path / "db" / "mlflow.db"
    mlflow_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{mlflow_db.as_posix()}"

    # 1. Generate positive-bearing fixtures spanning train / val / test
    ps_csv = generate_paysim_fixture(raw_dir / "paysim", seed=42, num_rows=240)
    generate_elliptic_fixture(raw_dir / "elliptic", seed=42, num_nodes=130)

    # 2. Ingest offline (PostgreSQL/Neo4j skipped for offline gate)
    ingest_rc = run_ingestion.main(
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
    assert ingest_rc == 0
    _ = capsys.readouterr()

    # 3. Causal Feature Engineering for both datasets
    ps_feat_map = build_paysim_feature_matrices(proc_dir / "paysim")
    el_feat_map = build_elliptic_feature_matrices(proc_dir / "elliptic")
    assert set(ps_feat_map.keys()) == {"paysim_pre_tx_causal", "paysim_full_record"}
    assert set(el_feat_map.keys()) == {"elliptic_local_only", "elliptic_tabular_paper", "elliptic_full_causal"}

    # 4. Run Phase 04 Training Suite + MLflow logging
    train_rc = run_training.main(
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
    )
    assert train_rc == 0
    train_out = capsys.readouterr().out
    train_summary = json.loads(train_out[train_out.index("{") :])

    ps_runs = train_summary["datasets"]["paysim"]
    el_runs = train_summary["datasets"]["elliptic"]
    ps_families = {(r["feature_track"], r["model_family"]) for r in ps_runs}
    el_families = {(r["feature_track"], r["model_family"]) for r in el_runs}

    assert ("rule_isFlaggedFraud_only", "rule_baseline") in ps_families
    assert ("paysim_tabular_only", "xgboost") in ps_families
    assert ("paysim_pre_tx_causal", "xgboost") in ps_families
    assert ("paysim_full_record", "xgboost") in ps_families
    assert ("paysim_pre_tx_causal", "logistic_regression") in ps_families
    assert ("paysim_pre_tx_causal", "random_forest") in ps_families
    assert ("paysim_pre_tx_causal", "isolation_forest") in ps_families

    assert ("elliptic_local_only", "xgboost") in el_families
    assert ("elliptic_tabular_paper", "xgboost") in el_families
    assert ("elliptic_full_causal", "xgboost") in el_families
    assert ("elliptic_full_causal", "logistic_regression") in el_families
    assert ("elliptic_full_causal", "random_forest") in el_families

    # Verify XGBoost SHAP exact additivity & Elliptic unknown exclusion
    for run in ps_runs + el_runs:
        if run["model_family"] == "xgboost":
            assert run["global_shap"]["max_additivity_error"] < 1e-4
            assert run["test_metrics"]["is_probability"] is True
        elif run["model_family"] == "isolation_forest":
            assert run["test_metrics"]["is_probability"] is False

    el_xgb_full = next(
        r for r in el_runs if r["feature_track"] == "elliptic_full_causal" and r["model_family"] == "xgboost"
    )
    assert sum(el_xgb_full["unknown_excluded_counts"].values()) > 0

    # Verify MLflow tracking DB recorded experiments and runs cleanly
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    ps_exp_runs = mlflow.search_runs(experiment_names=["aml-paysim-experiments"])
    el_exp_runs = mlflow.search_runs(experiment_names=["aml-elliptic-experiments"])
    assert len(ps_exp_runs) >= 7
    assert len(el_exp_runs) >= 6

    el_art_names = {a.path for a in client.list_artifacts(el_xgb_full["mlflow_run_id"])}
    assert {"model.joblib", "calibrator.joblib", "global_shap.json", "metadata.json", "per_step_drift.csv"} <= el_art_names

    # Confirm latest bundle pointers point to XGBoost + ProbabilityCalibrator (not Isolation Forest)
    ps_model, ps_cal, ps_meta = load_trained_bundle(
        DatasetId.PAYSIM, "paysim_pre_tx_causal", artifacts_dir=artifacts_dir
    )
    assert ps_meta["model_family"] == "xgboost"
    assert hasattr(ps_cal, "best_method") and hasattr(ps_model, "predict_proba")

    # 5. Batch Scoring + Top-k SHAP precomputation -> SQLite `scored_records`
    score_rc = run_batch_scoring.main(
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
    )
    assert score_rc == 0
    score_out = capsys.readouterr().out
    score_summary = json.loads(score_out[score_out.index("{") :])
    assert score_summary["paysim"]["total_upserted"] > 0
    assert score_summary["elliptic"]["total_upserted"] > 0

    # 6. Verify ScoreRepository queue & strict absence of ground truth
    score_repo = ScoreRepository(db_path)
    ps_alerts, ps_total = score_repo.list_alerts(DatasetId.PAYSIM, split="test", page=1, page_size=20)
    el_alerts, el_total = score_repo.list_alerts(DatasetId.ELLIPTIC, split="test", page=1, page_size=20)
    assert ps_total > 0 and len(ps_alerts) > 0
    assert el_total > 0 and len(el_alerts) > 0

    for row in (*ps_alerts, *el_alerts):
        assert 0.0 <= float(row["risk_score"]) <= 100.0
        assert 0.0 <= float(row["calibrated_probability"]) <= 1.0
        assert 0.0 <= float(row["graph_contrib_ratio"]) <= 1.0
        shap_items = row["top_attributions"]
        assert isinstance(shap_items, list) and len(shap_items) > 0
        for forbidden in ("isFraud", "isFlaggedFraud", "proxy_ground_truth", "class"):
            assert forbidden not in row

    conn = connect_sqlite(db_path)
    try:
        conn.row_factory = sqlite3.Row
        scored_cols = {r["name"] for r in conn.execute("PRAGMA table_info(scored_records);").fetchall()}
        assert not ({"isFraud", "isFlaggedFraud", "proxy_ground_truth", "class"} & scored_cols)
    finally:
        conn.close()

    # 7. Verify DatasetAdapter.score_and_explain() end-to-end on real test records
    ps_adapter = PaySimAdapter(
        paysim_dir=raw_dir / "paysim",
        processed_dir=proc_dir / "paysim",
        artifacts_dir=artifacts_dir,
    )
    el_adapter = EllipticAdapter(
        elliptic_dir=raw_dir / "elliptic",
        processed_dir=proc_dir / "elliptic",
        artifacts_dir=artifacts_dir,
    )

    ps_assessment = ps_adapter.score_and_explain(ps_alerts[0]["record_id"], feature_track="paysim_pre_tx_causal")
    el_assessment = el_adapter.score_and_explain(el_alerts[0]["record_id"], feature_track="elliptic_full_causal")
    assert isinstance(ps_assessment, CanonicalRiskAssessment)
    assert isinstance(el_assessment, CanonicalRiskAssessment)
    assert ps_assessment.dataset_id == DatasetId.PAYSIM
    assert el_assessment.dataset_id == DatasetId.ELLIPTIC
    assert len(ps_assessment.top_attributions) > 0
    assert len(el_assessment.top_attributions) > 0
    assert any(abs(a.shap_value) > 0.0 for a in ps_assessment.top_attributions)
    assert any(abs(a.shap_value) > 0.0 for a in el_assessment.top_attributions)
    assert len({round(float(r["calibrated_probability"]), 4) for r in el_alerts}) >= 2
