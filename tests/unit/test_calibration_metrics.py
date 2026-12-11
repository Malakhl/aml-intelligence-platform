"""Phase 04 unit tests for validation-only calibration, metrics, single-class slices, and baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.exceptions import DataLeakageError
from domain.enums import RiskTier
from ml.baselines import (
    evaluate_paysim_rule_baseline,
    score_isolation_forest,
    train_isolation_forest,
    train_logistic_regression,
    train_random_forest,
)
from ml.calibration import (
    ProbabilityCalibrator,
    calibrated_prob_to_risk_score,
    expected_calibration_error,
    map_risk_tier,
    select_f1_threshold,
)
from ml.evaluation import (
    evaluate_binary_predictions,
    evaluate_per_timestep,
    precision_at_top_k,
    recall_at_fixed_fpr,
)


def test_calibration_and_threshold_reject_test_and_train_splits() -> None:
    probs = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    y = np.array([0, 0, 1, 1, 0, 1])

    with pytest.raises(DataLeakageError, match="strictly on 'val' split only"):
        ProbabilityCalibrator().fit(
            probs, y, splits=np.array(["val", "val", "val", "test", "val", "val"])
        )

    with pytest.raises(DataLeakageError, match="strictly on 'val' split only"):
        ProbabilityCalibrator().fit(
            probs, y, splits=np.array(["train", "train", "train", "train", "train", "train"])
        )

    with pytest.raises(DataLeakageError, match="strictly on 'val' split only"):
        select_f1_threshold(probs, y, splits=np.array(["val", "val", "test", "val", "val", "val"]))


def test_calibrator_selects_valid_estimator_and_maps_risk_tiers() -> None:
    rng = np.random.default_rng(42)
    y_val = np.array([0] * 40 + [1] * 10)
    raw_val = np.clip(
        np.where(y_val == 1, rng.uniform(0.55, 0.98, size=50), rng.uniform(0.02, 0.45, size=50)),
        0.001,
        0.999,
    )
    splits_val = np.full(50, "val", dtype=object)

    calibrator = ProbabilityCalibrator().fit(raw_val, y_val, splits=splits_val)
    assert calibrator.best_method in {"isotonic", "sigmoid"}
    assert set(calibrator.validation_metrics.keys()) == {"isotonic", "sigmoid"}
    assert 0.0 <= calibrator.decision_threshold <= 1.0

    cal_probs = calibrator.predict_proba(raw_val)
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))

    risk_scores = calibrated_prob_to_risk_score(cal_probs)
    assert np.all((risk_scores >= 0.0) & (risk_scores <= 100.0))

    assert map_risk_tier(10.0) == RiskTier.LOW
    assert map_risk_tier(35.0) == RiskTier.MEDIUM
    assert map_risk_tier(65.0) == RiskTier.HIGH
    assert map_risk_tier(85.0) == RiskTier.CRITICAL
    assert map_risk_tier(99.9) == RiskTier.CRITICAL


def test_evaluation_metrics_and_single_class_slice_graceful_handling() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.15, 0.25, 0.65, 0.75, 0.85, 0.95])

    metrics = evaluate_binary_predictions(
        y_true,
        y_prob,
        threshold=0.5,
        is_probability=True,
        fixed_fpr_targets=(0.01, 0.05),
        top_k_budgets=(3, 50),
    )
    assert metrics["status"] == "ok"
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["f1_at_threshold"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == {"tn": 4, "fp": 0, "fn": 0, "tp": 4}
    assert metrics["precision_at_k"]["3"]["precision"] == pytest.approx(1.0)
    assert metrics["precision_at_k"]["50"]["evaluated_k"] == 8  # handles K > N accurately
    assert metrics["brier_score"] is not None and metrics["ece"] is not None
    assert expected_calibration_error(y_true, y_prob) >= 0.0
    assert recall_at_fixed_fpr(y_true, y_prob, 0.01) == pytest.approx(1.0)

    # Single-class slices must NOT crash and must return None for ill-defined metrics
    single_y = np.array([0, 0, 0, 0])
    single_p = np.array([0.1, 0.2, 0.3, 0.4])
    single_metrics = evaluate_binary_predictions(single_y, single_p, threshold=0.5)
    assert single_metrics["status"] == "skipped_single_class"
    assert single_metrics["pr_auc"] is None
    assert single_metrics["roc_auc"] is None
    assert single_metrics["brier_score"] is None
    assert single_metrics["recall_at_fpr"]["0.0100"] is None
    assert precision_at_top_k(single_y, single_p, 10) == (0.0, 4)

    # Per-timestep evaluation marks single-class step cleanly
    steps = np.array([10, 10, 10, 10, 11, 11, 11, 11])
    y_step_mix = np.array([0, 0, 0, 0, 0, 1, 0, 1])
    drift_df = evaluate_per_timestep(y_step_mix, y_prob, steps, threshold=0.5)
    assert drift_df.loc[drift_df["temporal_index"] == 10, "status"].iloc[0] == "skipped_single_class"
    assert pd.isna(drift_df.loc[drift_df["temporal_index"] == 10, "pr_auc"].iloc[0])
    assert drift_df.loc[drift_df["temporal_index"] == 11, "status"].iloc[0] == "ok"


def test_isolation_forest_non_probability_semantics_and_rule_baseline() -> None:
    rng = np.random.default_rng(7)
    X_train = rng.normal(0.0, 1.0, size=(60, 4))
    X_val = np.vstack([rng.normal(0.0, 1.0, size=(10, 4)), np.full((3, 4), 8.0)])
    y_train = np.array([0] * 50 + [1] * 10)

    with pytest.raises(DataLeakageError):
        train_isolation_forest(X_train, splits=np.full(60, "test", dtype=object))
    with pytest.raises(DataLeakageError):
        train_logistic_regression(X_train, y_train, splits=np.full(60, "val", dtype=object))
    with pytest.raises(DataLeakageError):
        train_random_forest(X_train, y_train, splits=np.full(60, "val", dtype=object))

    iso, ref = train_isolation_forest(X_train, splits=np.full(60, "train", dtype=object), n_estimators=50)
    scored = score_isolation_forest(iso, ref, X_val)
    assert (scored["anomaly_score"] >= 0.0).all() and (scored["anomaly_score"] <= 100.0).all()
    # Outliers should score much higher anomaly rank than inliers
    assert float(scored["anomaly_score"][-3:].mean()) > float(scored["anomaly_score"][:10].mean())

    labels_df = pd.DataFrame(
        {
            "split": ["test", "test", "test", "test"],
            "isFraud": [1, 1, 0, 0],
            "isFlaggedFraud": [1, 0, 0, 0],
        }
    )
    rule_res = evaluate_paysim_rule_baseline(labels_df, split="test")
    assert rule_res["model_family"] == "rule_isFlaggedFraud"
    assert rule_res["is_probability"] is False
    assert rule_res["recall_at_threshold"] == pytest.approx(0.5)
    assert rule_res["precision_at_threshold"] == pytest.approx(1.0)
