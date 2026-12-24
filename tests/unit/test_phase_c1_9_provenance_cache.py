"""Phase C1.9 independent adversarial regression tests."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from core.config import Settings
from core.exceptions import (
    ProvenanceMismatchError,
    ScoringResourceUnavailableError,
)
from domain.enums import DatasetId
from ml import model_cache, scoring as scoring_module
from ml.model_cache import (
    clear_model_cache,
    clear_shap_cache,
    sha256_file,
)
from xai.shap_engine import get_cached_tree_explainer
from ml.provenance import read_paysim_manifest, verify_elliptic_identity, verify_paysim_provenance
from ml.split_resolution import resolve_record_split
from ml.trainer import load_trained_bundle
from xai.shap_engine import explain_xgboost_batch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAYSIM_FEATURES = ["amount", "log1p_amount", "oldbalanceOrg"]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        project_root=PROJECT_ROOT,
        data_raw_dir=tmp_path / "raw",
        data_processed_dir=tmp_path / "processed",
        data_artifacts_dir=tmp_path / "artifacts",
        sqlite_db_path=tmp_path / "db" / "aml_ops.db",
    )


def _fit_tiny_artifact(feature_names: list[str]) -> tuple[xgb.XGBClassifier, Any]:
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(0.0, 1.0, size=(80, len(feature_names))), columns=feature_names)
    y = (X[feature_names[0]] > 0.0).astype(np.int64).to_numpy()
    model = xgb.XGBClassifier(
        n_estimators=5,
        max_depth=2,
        learning_rate=0.2,
        random_state=7,
        eval_metric="logloss",
        tree_method="hist",
    )
    model.fit(X, y)
    return model, None


def _write_bundle(tmp_path: Path, run_id: str, feature_names: list[str] | None = None) -> Path:
    names = list(feature_names or PAYSIM_FEATURES)
    model, _ = _fit_tiny_artifact(names)
    from ml.calibration import ProbabilityCalibrator

    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(0.0, 1.0, size=(80, len(names))), columns=names)
    y = (X[names[0]] > 0.0).astype(np.int64).to_numpy()
    raw = np.clip(np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64), 0.0, 1.0)
    calibrator = ProbabilityCalibrator().fit(raw, y, splits=np.full(len(y), "val", dtype=object))
    art = tmp_path / "artifacts"
    bundle_dir = art / "models" / "paysim" / run_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, bundle_dir / "model.joblib")
    joblib.dump(calibrator, bundle_dir / "calibrator.joblib")
    metadata = {
        "run_id": run_id,
        "dataset_id": "paysim",
        "feature_track": "paysim_tabular_only",
        "model_family": "xgboost",
        "feature_names": names,
        "params": {"feature_count": len(names)},
    }
    (bundle_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    pointer = art / "models" / "paysim" / "latest_paysim_tabular_only.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps({"run_id": run_id, "bundle_dir": str(bundle_dir)}), encoding="utf-8"
    )
    return bundle_dir


# ---------------------------------------------------------------------------
# Split resolution
# ---------------------------------------------------------------------------


def test_split_resolution_missing_record_raises_keyerror(tmp_path: Path) -> None:
    # Build a minimal processed directory with one split and one record.
    processed = tmp_path / "processed" / "paysim"
    split_dir = processed / "splits"
    split_dir.mkdir(parents=True)
    pd.DataFrame({"record_id": ["r1"], "step": [1]}).to_parquet(split_dir / "test.parquet", index=False)
    with pytest.raises(KeyError):
        resolve_record_split(DatasetId.PAYSIM, "missing", processed, file_kind="splits", columns=["record_id"])


def test_split_resolution_duplicate_across_splits_raises(tmp_path: Path) -> None:
    processed = tmp_path / "processed" / "paysim"
    split_dir = processed / "splits"
    split_dir.mkdir(parents=True)
    pd.DataFrame({"record_id": ["r1"], "step": [1]}).to_parquet(split_dir / "test.parquet", index=False)
    pd.DataFrame({"record_id": ["r1"], "step": [2]}).to_parquet(split_dir / "val.parquet", index=False)
    with pytest.raises(ProvenanceMismatchError):
        resolve_record_split(DatasetId.PAYSIM, "r1", processed, file_kind="splits", columns=["record_id"])


def test_split_resolution_duplicate_within_split_raises(tmp_path: Path) -> None:
    processed = tmp_path / "processed" / "paysim"
    split_dir = processed / "splits"
    split_dir.mkdir(parents=True)
    pd.DataFrame({"record_id": ["r1", "r1"], "step": [1, 2]}).to_parquet(split_dir / "test.parquet", index=False)
    with pytest.raises(ProvenanceMismatchError):
        resolve_record_split(DatasetId.PAYSIM, "r1", processed, file_kind="splits", columns=["record_id"])


def test_split_resolution_returns_exact_split(tmp_path: Path) -> None:
    processed = tmp_path / "processed" / "paysim"
    split_dir = processed / "splits"
    split_dir.mkdir(parents=True)
    pd.DataFrame({"record_id": ["r1"], "step": [7]}).to_parquet(split_dir / "val.parquet", index=False)
    resolved = resolve_record_split(DatasetId.PAYSIM, "r1", processed, file_kind="splits", columns=["record_id", "step"])
    assert resolved.split == "val"
    assert resolved.row["step"] == 7


# ---------------------------------------------------------------------------
# PaySim provenance
# ---------------------------------------------------------------------------


def test_paysim_provenance_record_id_mismatch() -> None:
    feature_row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    split_row = {"record_id": "b", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=feature_row, split_row=split_row)


def test_paysim_provenance_source_row_index_mismatch() -> None:
    row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    bad_split = dict(row, source_row_index=2)
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=row, split_row=bad_split)


def test_paysim_provenance_file_sha256_mismatch() -> None:
    row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    bad_split = dict(row, file_sha256="b" * 64)
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=row, split_row=bad_split)


def test_paysim_provenance_step_mismatch() -> None:
    row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    bad_split = dict(row, step=6)
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=row, split_row=bad_split)


def test_paysim_provenance_focal_edge_mismatch() -> None:
    from domain.contracts import PaySimTransferEdge

    sha = "a" * 64
    rid = f"ps_{sha}_0000002_0000000000000000"
    row = {"record_id": rid, "source_row_index": 1, "file_sha256": sha, "step": 5}
    edge = PaySimTransferEdge(
        record_id=rid,
        source_row_index=2,
        file_sha256=sha,
        source_account="C1",
        target_account="C2",
        step=5,
        tx_type="TRANSFER",
        amount=1.0,
        is_focal_record=True,
    )
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=row, focal_edge=edge)


def test_paysim_manifest_missing_raises(tmp_path: Path) -> None:
    processed = tmp_path / "processed" / "paysim"
    processed.mkdir(parents=True)
    row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=row, split_row=dict(row), processed_dir=processed)


def test_paysim_manifest_malformed_raises(tmp_path: Path) -> None:
    processed = tmp_path / "processed" / "paysim"
    processed.mkdir(parents=True)
    (processed / "ingest_manifest.json").write_text("{bad json", encoding="utf-8")
    row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=row, split_row=dict(row), processed_dir=processed)


def test_paysim_manifest_incomplete_raises(tmp_path: Path) -> None:
    processed = tmp_path / "processed" / "paysim"
    processed.mkdir(parents=True)
    (processed / "ingest_manifest.json").write_text(json.dumps({"files": []}), encoding="utf-8")
    row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=row, split_row=dict(row), processed_dir=processed)


def test_paysim_manifest_hash_mismatch_raises(tmp_path: Path) -> None:
    processed = tmp_path / "processed" / "paysim"
    processed.mkdir(parents=True)
    (processed / "ingest_manifest.json").write_text(json.dumps({"file_sha256": "b" * 64}), encoding="utf-8")
    row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    with pytest.raises(ProvenanceMismatchError):
        verify_paysim_provenance(record_id="a", feature_row=row, split_row=dict(row), processed_dir=processed)


def test_paysim_manifest_valid_passes(tmp_path: Path) -> None:
    processed = tmp_path / "processed" / "paysim"
    processed.mkdir(parents=True)
    (processed / "ingest_manifest.json").write_text(json.dumps({"file_sha256": "a" * 64}), encoding="utf-8")
    row = {"record_id": "a", "source_row_index": 1, "file_sha256": "a" * 64, "step": 5}
    verify_paysim_provenance(record_id="a", feature_row=row, split_row=dict(row), processed_dir=processed)


# ---------------------------------------------------------------------------
# Elliptic provenance
# ---------------------------------------------------------------------------


def test_elliptic_identity_txid_mismatch() -> None:
    split_row = {"txId": "other", "time_step": 5}
    with pytest.raises(ProvenanceMismatchError):
        verify_elliptic_identity("tx1", 5, split_row=split_row)


def test_elliptic_identity_time_step_mismatch() -> None:
    split_row = {"txId": "tx1", "time_step": 6}
    with pytest.raises(ProvenanceMismatchError):
        verify_elliptic_identity("tx1", 5, split_row=split_row)


def test_elliptic_identity_focal_node_mismatch() -> None:
    from domain.contracts import EllipticTxNode

    node = EllipticTxNode(tx_id="other", time_step=5, in_degree=0, out_degree=0, local_pagerank=0.0, is_focal_record=True)
    with pytest.raises(ProvenanceMismatchError):
        verify_elliptic_identity("tx1", 5, focal_node=node)


def test_elliptic_identity_absent_split_row() -> None:
    with pytest.raises(ProvenanceMismatchError):
        verify_elliptic_identity("tx1", 5, split_row=None)


# ---------------------------------------------------------------------------
# Model cache
# ---------------------------------------------------------------------------


def test_model_cache_invalidates_after_file_change(tmp_path: Path) -> None:
    clear_model_cache()
    clear_shap_cache()
    bundle_dir = _write_bundle(tmp_path, "run1")
    settings = _settings(tmp_path)
    art = tmp_path / "artifacts"
    m1, _, _ = load_trained_bundle(DatasetId.PAYSIM, "paysim_tabular_only", artifacts_dir=art, settings=settings)
    # Replace the model artifact with a different valid model in place.
    import numpy as np
    import xgboost as xgb

    replacement = xgb.XGBClassifier(n_estimators=3, max_depth=1, random_state=99, eval_metric="logloss", tree_method="hist")
    replacement.fit(np.arange(12).reshape(4, 3), np.array([0, 0, 1, 1]))
    joblib.dump(replacement, bundle_dir / "model.joblib")
    m2, _, _ = load_trained_bundle(DatasetId.PAYSIM, "paysim_tabular_only", artifacts_dir=art, settings=settings, run_id="run1")
    assert m1 is not m2


def test_model_cache_different_runs_do_not_share_objects(tmp_path: Path) -> None:
    clear_model_cache()
    clear_shap_cache()
    _write_bundle(tmp_path, "run_a")
    _write_bundle(tmp_path, "run_b")
    settings = _settings(tmp_path)
    art = tmp_path / "artifacts"
    ma, _, _ = load_trained_bundle(DatasetId.PAYSIM, "paysim_tabular_only", artifacts_dir=art, run_id="run_a", settings=settings)
    mb, _, _ = load_trained_bundle(DatasetId.PAYSIM, "paysim_tabular_only", artifacts_dir=art, run_id="run_b", settings=settings)
    assert ma is not mb


def test_model_cache_concurrent_same_key_returns_same_object(tmp_path: Path) -> None:
    clear_model_cache()
    clear_shap_cache()
    _write_bundle(tmp_path, "run_conc")
    settings = _settings(tmp_path)
    art = tmp_path / "artifacts"

    def load() -> Any:
        return load_trained_bundle(DatasetId.PAYSIM, "paysim_tabular_only", artifacts_dir=art, run_id="run_conc", settings=settings)[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: load(), range(16)))
    assert all(r is results[0] for r in results)


# ---------------------------------------------------------------------------
# SHAP cache
# ---------------------------------------------------------------------------


def test_shap_cache_isolates_feature_names(tmp_path: Path) -> None:
    clear_shap_cache()
    model, _ = _fit_tiny_artifact(PAYSIM_FEATURES)
    e1 = get_cached_tree_explainer(model, DatasetId.PAYSIM, PAYSIM_FEATURES, run_id="r", model_digest="d")
    e2 = get_cached_tree_explainer(model, DatasetId.PAYSIM, list(reversed(PAYSIM_FEATURES)), run_id="r", model_digest="d")
    assert e1 is not e2


def test_shap_cached_matches_fresh_and_additivity() -> None:
    clear_shap_cache()
    model, _ = _fit_tiny_artifact(PAYSIM_FEATURES)
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(12, len(PAYSIM_FEATURES))), columns=PAYSIM_FEATURES)
    cached_result = explain_xgboost_batch(model, X, DatasetId.PAYSIM, top_k=3)
    fresh_explainer = __import__("xai.shap_engine", fromlist=["create_xgb_tree_explainer"]).create_xgb_tree_explainer(model)
    fresh_result = explain_xgboost_batch(model, X, DatasetId.PAYSIM, top_k=3, explainer=fresh_explainer)
    np.testing.assert_allclose(cached_result.shap_values, fresh_result.shap_values, rtol=0, atol=1e-9)
    assert cached_result.max_additivity_error < 1e-4


def test_shap_concurrent_calls_do_not_crash() -> None:
    clear_shap_cache()
    model, _ = _fit_tiny_artifact(PAYSIM_FEATURES)
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(8, len(PAYSIM_FEATURES))), columns=PAYSIM_FEATURES)

    def run() -> Any:
        return explain_xgboost_batch(model, X, DatasetId.PAYSIM, top_k=2)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: run(), range(16)))
    first = results[0].shap_values
    for result in results:
        np.testing.assert_allclose(result.shap_values, first, rtol=0, atol=1e-9)


def test_shap_changed_feature_count_creates_different_cache() -> None:
    clear_shap_cache()
    model2, _ = _fit_tiny_artifact(PAYSIM_FEATURES[:2])
    e1 = get_cached_tree_explainer(model2, DatasetId.PAYSIM, PAYSIM_FEATURES[:2], run_id="r", model_digest="d")
    e2 = get_cached_tree_explainer(model2, DatasetId.PAYSIM, PAYSIM_FEATURES[:1], run_id="r", model_digest="d")
    # Different feature tuples must not reuse the same cached explainer.
    assert e1 is not e2


# ---------------------------------------------------------------------------
# API compatibility
# ---------------------------------------------------------------------------


def test_provenance_mismatch_maps_to_409(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import api.routers.analyze as analyze_router

    class _FailingRegistry:
        def get(self, _dataset_id: DatasetId) -> Any:
            raise ProvenanceMismatchError("PaySim source_row_index differs.")

    monkeypatch.setattr(analyze_router, "build_adapter_registry", lambda _settings: _FailingRegistry())
    from fastapi.testclient import TestClient

    from api.main import create_app

    client = TestClient(create_app(_settings(tmp_path)))
    with client:
        resp = client.post("/api/v1/analyze", json={"dataset_id": "paysim", "record_id": "r"})
    assert resp.status_code == 409
    body = resp.json()
    assert body["title"] == "Evidence Provenance Mismatch"
    assert str(tmp_path) not in body["detail"]


def test_legacy_assessment_split_defaults_to_none() -> None:
    from domain.contracts import CanonicalRiskAssessment, GraphOntology, PaySimAccountGraphPayload, RiskTier
    from domain.enums import DatasetId

    sha = "a" * 64
    focal = f"ps_{sha}_0000003_1234567890abcdef"
    assessment = CanonicalRiskAssessment(
        dataset_id=DatasetId.PAYSIM,
        record_id=focal,
        entity_focus_label="x",
        graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
        temporal_index=1,
        model_run_id="run",
        raw_probability=0.5,
        calibrated_probability=0.5,
        risk_score=50.0,
        risk_tier=RiskTier.MEDIUM,
        label_semantics_disclaimer="disclaimer text long enough",
        shap_base_value=0.0,
        top_attributions=[],
        graph_contribution_ratio=0.0,
        subgraph=PaySimAccountGraphPayload(focal_record_id=focal, hop_depth=1, nodes=[], edges=[]),
    )
    assert assessment.split is None
    assert assessment.model_dump()["split"] is None
