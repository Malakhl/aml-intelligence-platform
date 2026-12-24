"""Phase C1.5 tests: bundle validation, feature provenance, SHAP share denominators, safe scoring errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from agents.nodes.explainability_agent import build_deterministic_explainability_payload
from api.main import create_app
from core.config import Settings
from core.exceptions import (
    FeatureValidationError,
    InvalidFeatureTrackError,
    ModelBundleNotFoundError,
    ModelBundleValidationError,
    ScoringResourceUnavailableError,
    ShapAdditivityError,
)
from domain.contracts import (
    CanonicalRiskAssessment,
    PaySimAccountGraphPayload,
    PaySimAccountNode,
    PaySimTransferEdge,
    ShapFeatureAttribution,
)
from domain.enums import (
    AttributionDirection,
    DatasetId,
    FeatureGroup,
    GraphOntology,
    PaySimTxType,
    RiskTier,
)
from ml import scoring as scoring_module
from ml.calibration import ProbabilityCalibrator
from ml.trainer import load_trained_bundle
from xai.feature_translator import summarize_attribution_shares
from xai.shap_engine import assert_shap_additivity, compute_global_shap_summary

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


def _fit_tiny_artifact(feature_names: list[str]) -> tuple[xgb.XGBClassifier, ProbabilityCalibrator]:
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
    raw = np.clip(np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64), 0.0, 1.0)
    calibrator = ProbabilityCalibrator().fit(raw, y, splits=np.full(len(y), "val", dtype=object))
    return model, calibrator


def _write_bundle(
    artifacts_dir: Path,
    *,
    run_id: str,
    dataset_id: str = "paysim",
    feature_track: str = "paysim_tabular_only",
    model_family: str = "xgboost",
    feature_names: list[str] | None = None,
    feature_count: int | None = None,
    model: Any = None,
    calibrator: Any = None,
) -> Path:
    names = list(feature_names or PAYSIM_FEATURES)
    fitted_model, fitted_calibrator = _fit_tiny_artifact(names)
    bundle_dir = artifacts_dir / "models" / dataset_id / run_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model if model is not None else fitted_model, bundle_dir / "model.joblib")
    joblib.dump(calibrator if calibrator is not None else fitted_calibrator, bundle_dir / "calibrator.joblib")
    metadata = {
        "run_id": run_id,
        "mlflow_run_id": "mlflow_test",
        "dataset_id": dataset_id,
        "feature_track": feature_track,
        "model_family": model_family,
        "params": {
            "feature_count": len(names) if feature_count is None else feature_count,
        },
        "feature_names": names,
    }
    (bundle_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return bundle_dir


def _write_pointer(artifacts_dir: Path, dataset_id: str, feature_track: str, payload: dict[str, Any]) -> None:
    pointer_path = artifacts_dir / "models" / dataset_id / f"latest_{feature_track}.json"
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    pointer_path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_bundle_rejects_unsupported_feature_track(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    _write_bundle(art, run_id="paysim_tabular_only_xgboost_00000001")
    with pytest.raises(InvalidFeatureTrackError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "not_a_real_track",
            artifacts_dir=art,
            settings=_settings(tmp_path),
        )


def test_load_bundle_missing_pointer_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(ModelBundleNotFoundError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_pre_tx_causal",
            artifacts_dir=tmp_path / "artifacts",
            settings=_settings(tmp_path),
        )


def test_load_bundle_run_id_does_not_bypass_feature_track_validation(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    run_id = "paysim_tabular_only_xgboost_00000001"
    _write_bundle(art, run_id=run_id, feature_track="paysim_tabular_only")
    with pytest.raises(ModelBundleValidationError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_pre_tx_causal",
            artifacts_dir=art,
            run_id=run_id,
            settings=_settings(tmp_path),
        )


def test_load_bundle_rejects_dataset_mismatch(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    run_id = "elliptic_full_causal_xgboost_00000001"
    _write_bundle(
        art,
        run_id=run_id,
        dataset_id="elliptic",
        feature_track="elliptic_full_causal",
    )
    # Cross-dataset request cannot resolve another dataset's bundle folder.
    with pytest.raises(ModelBundleNotFoundError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_pre_tx_causal",
            artifacts_dir=art,
            run_id=run_id,
            settings=_settings(tmp_path),
        )


def test_load_bundle_rejects_feature_order_and_count_mismatch(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    order_bundle = _write_bundle(art, run_id="paysim_tabular_only_xgboost_00000002")
    order_meta = json.loads((order_bundle / "metadata.json").read_text(encoding="utf-8"))
    order_meta["feature_names"] = list(reversed(PAYSIM_FEATURES))
    (order_bundle / "metadata.json").write_text(json.dumps(order_meta), encoding="utf-8")
    with pytest.raises(ModelBundleValidationError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_tabular_only",
            artifacts_dir=art,
            run_id="paysim_tabular_only_xgboost_00000002",
            settings=_settings(tmp_path),
        )

    _write_bundle(art, run_id="paysim_tabular_only_xgboost_00000003", feature_count=99)
    with pytest.raises(ModelBundleValidationError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_tabular_only",
            artifacts_dir=art,
            run_id="paysim_tabular_only_xgboost_00000003",
            settings=_settings(tmp_path),
        )


def test_load_bundle_rejects_unsupported_model_family_and_model_type(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    _write_bundle(
        art,
        run_id="paysim_tabular_only_random_forest_00000001",
        model_family="random_forest",
        feature_track="paysim_tabular_only",
    )
    with pytest.raises(ModelBundleValidationError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_tabular_only",
            artifacts_dir=art,
            run_id="paysim_tabular_only_random_forest_00000001",
            settings=_settings(tmp_path),
        )

    _write_bundle(
        art,
        run_id="paysim_tabular_only_xgboost_00000004",
        model={"not": "a classifier"},
        feature_track="paysim_tabular_only",
    )
    with pytest.raises(ModelBundleValidationError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_tabular_only",
            artifacts_dir=art,
            run_id="paysim_tabular_only_xgboost_00000004",
            settings=_settings(tmp_path),
        )


def test_load_bundle_rejects_unfitted_calibrator(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    _write_bundle(
        art,
        run_id="paysim_tabular_only_xgboost_00000005",
        feature_track="paysim_tabular_only",
        calibrator=ProbabilityCalibrator(),
    )
    with pytest.raises(ModelBundleValidationError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_tabular_only",
            artifacts_dir=art,
            run_id="paysim_tabular_only_xgboost_00000005",
            settings=_settings(tmp_path),
        )


def test_load_bundle_rejects_pointer_outside_artifacts(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    outside = _write_bundle(tmp_path / "outside", run_id="paysim_tabular_only_xgboost_00000006")
    _write_pointer(
        art,
        "paysim",
        "paysim_tabular_only",
        {
            "run_id": outside.name,
            "bundle_dir": str(outside),
            "dataset_id": "paysim",
            "feature_track": "paysim_tabular_only",
        },
    )
    with pytest.raises(ModelBundleValidationError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_tabular_only",
            artifacts_dir=art,
            settings=_settings(tmp_path),
        )


def test_load_bundle_accepts_valid_trusted_bundle(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    run_id = "paysim_tabular_only_xgboost_00000007"
    _write_bundle(art, run_id=run_id, feature_track="paysim_tabular_only")
    _write_pointer(
        art,
        "paysim",
        "paysim_tabular_only",
        {
            "run_id": run_id,
            "bundle_dir": str(art / "models" / "paysim" / run_id),
            "dataset_id": "paysim",
            "feature_track": "paysim_tabular_only",
        },
    )
    model, calibrator, metadata = load_trained_bundle(
        DatasetId.PAYSIM,
        "paysim_tabular_only",
        artifacts_dir=art,
        settings=_settings(tmp_path),
    )
    assert isinstance(model, xgb.XGBClassifier)
    assert isinstance(calibrator, ProbabilityCalibrator)
    assert metadata["feature_names"] == PAYSIM_FEATURES


def test_load_bundle_unreadable_artifact_raises_resource_unavailable(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    run_id = "paysim_tabular_only_xgboost_00000008"
    bundle_dir = _write_bundle(art, run_id=run_id, feature_track="paysim_tabular_only")
    (bundle_dir / "model.joblib").write_bytes(b"not a joblib artifact")
    with pytest.raises(ScoringResourceUnavailableError):
        load_trained_bundle(
            DatasetId.PAYSIM,
            "paysim_tabular_only",
            artifacts_dir=art,
            run_id=run_id,
            settings=_settings(tmp_path),
        )


def _write_paysim_features(processed_dir: Path, track: str, split: str, columns: list[str]) -> None:
    feat_dir = processed_dir / "paysim" / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    rows = {
        "record_id": ["ps_" + "a" * 64 + f"_{i:07d}_" + f"{i:016x}" for i in range(4)],
        "step": [10, 11, 12, 13],
    }
    rng = np.random.default_rng(3)
    for col in columns:
        rows[col] = rng.normal(0.0, 1.0, size=4).tolist()
    pd.DataFrame(rows).to_parquet(feat_dir / f"{track}_{split}.parquet", index=False)


def test_iter_scored_records_records_actual_track_source_and_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    processed_dir = tmp_path / "processed" / "paysim"
    _write_paysim_features(tmp_path / "processed", "paysim_pre_tx_causal", "test", PAYSIM_FEATURES)
    model, calibrator = _fit_tiny_artifact(PAYSIM_FEATURES)
    metadata = {
        "run_id": "paysim_tabular_only_xgboost_00000001",
        "dataset_id": "paysim",
        "feature_track": "paysim_tabular_only",
        "model_family": "xgboost",
        "feature_names": PAYSIM_FEATURES,
        "params": {"feature_count": len(PAYSIM_FEATURES)},
    }
    monkeypatch.setattr(
        scoring_module, "load_trained_bundle", lambda *a, **k: (model, calibrator, metadata)
    )

    rows = list(
        scoring_module.iter_scored_records_for_split(
            DatasetId.PAYSIM,
            "paysim_tabular_only",
            "test",
            processed_dataset_dir=processed_dir,
            settings=settings,
            batch_size=2,
        )
    )
    assert len(rows) == 4
    for row in rows:
        assert row["feature_track"] == "paysim_tabular_only"
        assert row["feature_source_track"] == "paysim_pre_tx_causal"
        assert row["split"] == "test"
        for forbidden in ("isFraud", "isFlaggedFraud", "proxy_ground_truth"):
            assert forbidden not in row


def test_iter_scored_records_rejects_missing_model_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    processed_dir = tmp_path / "processed" / "paysim"
    _write_paysim_features(tmp_path / "processed", "paysim_pre_tx_causal", "val", PAYSIM_FEATURES[:2])
    model, calibrator = _fit_tiny_artifact(PAYSIM_FEATURES[:2])
    metadata = {
        "run_id": "paysim_tabular_only_xgboost_00000001",
        "dataset_id": "paysim",
        "feature_track": "paysim_tabular_only",
        "model_family": "xgboost",
        "feature_names": PAYSIM_FEATURES,
    }
    monkeypatch.setattr(
        scoring_module, "load_trained_bundle", lambda *a, **k: (model, calibrator, metadata)
    )
    with pytest.raises(FeatureValidationError):
        list(
            scoring_module.iter_scored_records_for_split(
                DatasetId.PAYSIM,
                "paysim_tabular_only",
                "val",
                processed_dataset_dir=processed_dir,
                settings=settings,
            )
        )


def _attr(name: str, group: FeatureGroup, value: float) -> ShapFeatureAttribution:
    return ShapFeatureAttribution(
        feature_name=name,
        display_label=name,
        feature_group=group,
        raw_value=1.0,
        shap_value=value,
        direction=AttributionDirection.INCREASES_RISK if value >= 0 else AttributionDirection.DECREASES_RISK,
    )


def test_summarize_attribution_shares_uses_one_shared_denominator() -> None:
    attrs = [
        _attr("feat_2", FeatureGroup.ANONYMIZED_LOCAL, 3.0),
        _attr("tx_pagerank_le_t", FeatureGroup.GRAPH_TOPOLOGY, 1.0),
        _attr("feat_1", FeatureGroup.TABULAR_DOMAIN, -2.0),
    ]
    shares = summarize_attribution_shares(attrs)
    # |3| + |1| + |-2| = 6 is the single denominator for both shares.
    assert shares["total_abs_shap"] == 6.0
    assert shares["anonymized_feature_share"] == 0.5
    assert shares["topology_feature_share"] == round(1.0 / 6.0, 6)
    assert shares["anonymized_feature_share"] + shares["topology_feature_share"] <= 1.0

    zero = summarize_attribution_shares([_attr("feat_2", FeatureGroup.ANONYMIZED_LOCAL, 0.0)])
    assert zero["anonymized_feature_share"] == 0.0
    assert zero["topology_feature_share"] == 0.0
    assert summarize_attribution_shares([])["total_abs_shap"] == 0.0


def _minimal_paysim_assessment() -> CanonicalRiskAssessment:
    sha = "a" * 64
    focal = f"ps_{sha}_0000003_1234567890abcdef"
    other = f"ps_{sha}_0000001_0000000000000001"
    return CanonicalRiskAssessment(
        dataset_id=DatasetId.PAYSIM,
        record_id=focal,
        entity_focus_label="TRANSFER C100 -> C200 @ step 610",
        graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
        temporal_index=610,
        model_run_id="paysim_pre_tx_causal_xgboost_test",
        raw_probability=0.9,
        calibrated_probability=0.9,
        risk_score=90.0,
        risk_tier=RiskTier.CRITICAL,
        label_semantics_disclaimer=(
            "PaySim isFraud marks simulated account-takeover/cash-out fraud scenarios and is NOT "
            "a confirmed Anti-Money Laundering (AML) label."
        ),
        shap_base_value=-0.4,
        top_attributions=[
            _attr("amount", FeatureGroup.TABULAR_DOMAIN, 3.0),
            _attr("orig_out_tx_count_24h", FeatureGroup.GRAPH_TOPOLOGY, 1.0),
        ],
        graph_contribution_ratio=0.8,
        subgraph=PaySimAccountGraphPayload(
            focal_record_id=focal,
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
            edges=[
                PaySimTransferEdge(
                    record_id=focal,
                    source_row_index=3,
                    file_sha256=sha,
                    source_account="C100",
                    target_account="C200",
                    step=610,
                    tx_type=PaySimTxType.TRANSFER,
                    amount=10.0,
                    is_focal_record=True,
                ),
                PaySimTransferEdge(
                    record_id=other,
                    source_row_index=1,
                    file_sha256=sha,
                    source_account="C100",
                    target_account="C200",
                    step=600,
                    tx_type=PaySimTxType.CASH_OUT,
                    amount=5.0,
                    is_focal_record=False,
                ),
            ],
        ),
    )


def test_explainability_report_labels_top_k_scope_and_all_feature_ratio() -> None:
    assessment = _minimal_paysim_assessment()
    payload = build_deterministic_explainability_payload(assessment)
    assert payload["attribution_share_scope"] == "top_k_attributions"
    # Top-k denominator: |3| + |1| = 4 -> topology share 0.25
    assert payload["topology_feature_share"] == 0.25
    assert payload["anonymized_feature_share"] == 0.0
    # All-feature ratio is preserved and labelled separately
    assert payload["all_feature_graph_contribution_ratio"] == 0.8
    assert payload["topology_feature_share"] != payload["all_feature_graph_contribution_ratio"]
    assert "all-feature graph contribution ratio" in payload["explanation_notes"]


def test_shap_additivity_failure_raises_typed_error() -> None:
    with pytest.raises(ShapAdditivityError):
        assert_shap_additivity(0.0, np.array([[0.1, 0.2]]), np.array([1.0]))
    # ShapAdditivityError remains a ValueError for legacy callers.
    assert issubclass(ShapAdditivityError, ValueError)


def test_global_shap_summary_declares_all_feature_scope() -> None:
    model, _ = _fit_tiny_artifact(PAYSIM_FEATURES)
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(20, len(PAYSIM_FEATURES))), columns=PAYSIM_FEATURES)
    summary = compute_global_shap_summary(model, X, DatasetId.PAYSIM, top_k=2)
    assert summary["share_scope"] == "all_features"
    assert abs(sum(summary["feature_group_shares"].values()) - 1.0) < 1e-3


def _client_with_adapter_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception) -> TestClient:
    import api.routers.analyze as analyze_router

    class _FailingRegistry:
        def get(self, _dataset_id: DatasetId) -> Any:
            raise exc

    monkeypatch.setattr(analyze_router, "build_adapter_registry", lambda _settings: _FailingRegistry())
    app = create_app(_settings(tmp_path))
    return TestClient(app)


def _post_analyze(client: TestClient) -> Any:
    with client:
        return client.post(
            "/api/v1/analyze",
            json={"dataset_id": "paysim", "record_id": "ps_missing"},
        )


@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_title"),
    [
        (ModelBundleNotFoundError("No trained model bundle is available."), 404, "Model Bundle Not Found"),
        (ModelBundleValidationError("Model bundle identity does not match."), 400, "Invalid Model Bundle"),
        (FeatureValidationError("Feature matrix is missing model feature(s)."), 422, "Invalid Scoring Features"),
        (ShapAdditivityError("SHAP log-odds additivity check failed."), 500, "SHAP Additivity Verification Failed"),
        (ScoringResourceUnavailableError("Model bundle artifacts could not be loaded."), 503, "Scoring Resource Unavailable"),
    ],
)
def test_analyze_maps_scoring_errors_to_controlled_problem_responses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_status: int,
    expected_title: str,
) -> None:
    client = _client_with_adapter_error(tmp_path, monkeypatch, exc)
    resp = _post_analyze(client)
    assert resp.status_code == expected_status
    body = resp.json()
    assert body["title"] == expected_title
    assert body["status"] == expected_status
    # No internal filesystem paths in problem details.
    assert "\\\\" not in body["detail"]
    assert str(tmp_path) not in body["detail"]
