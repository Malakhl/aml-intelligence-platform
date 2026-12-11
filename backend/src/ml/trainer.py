"""Training, ablation, calibration, MLflow logging, and artifact persistence for PaySim and Elliptic."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError, DataLeakageError
from core.logging import get_logger
from domain.enums import DatasetId, FeatureGroup
from features.feature_registry import get_feature_group_map
from ml.baselines import (
    evaluate_paysim_rule_baseline,
    score_isolation_forest,
    train_isolation_forest,
    train_logistic_regression,
    train_random_forest,
)
from ml.calibration import ProbabilityCalibrator, calibrated_prob_to_risk_score
from ml.evaluation import evaluate_binary_predictions, evaluate_per_timestep
from xai.shap_engine import compute_global_shap_summary

logger = get_logger(__name__)

PAYSIM_TRAINING_TRACKS: tuple[str, ...] = (
    "paysim_tabular_only",
    "paysim_pre_tx_causal",
    "paysim_full_record",
)

ELLIPTIC_TRAINING_TRACKS: tuple[str, ...] = (
    "elliptic_local_only",
    "elliptic_tabular_paper",
    "elliptic_full_causal",
)


@dataclass
class LoadedSplitData:
    X_train: pd.DataFrame
    y_train: np.ndarray
    t_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    t_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    t_test: np.ndarray
    feature_names: list[str]
    unknown_excluded_counts: dict[str, int]


def resolve_mlflow_tracking_uri(settings: Settings) -> str:
    """Resolve MLflow tracking URI cleanly, creating SQLite parent directories when local."""
    uri = settings.mlflow_tracking_uri.strip()
    if uri.startswith("sqlite:///"):
        raw_db = uri[len("sqlite:///") :]
        db_path = Path(raw_db)
        if not db_path.is_absolute():
            db_path = (settings.project_root / db_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"
    return uri


def _load_paysim_splits(
    processed_paysim_dir: Path,
    track: str,
) -> LoadedSplitData:
    """Load strictly label-free PaySim feature splits joined to isolated labels for training/eval."""
    if track not in PAYSIM_TRAINING_TRACKS:
        raise ConfigurationError(f"Unsupported PaySim training track '{track}'.")
    src_track = "paysim_pre_tx_causal" if track == "paysim_tabular_only" else track
    features_dir = processed_paysim_dir / "features"
    labels_path = processed_paysim_dir / "labels_metadata.parquet"
    if not labels_path.is_file():
        raise ConfigurationError(f"Missing isolated PaySim labels_metadata.parquet at {labels_path}.")

    labels_df = pd.read_parquet(labels_path, columns=["record_id", "split", "isFraud"])
    label_map = dict(zip(labels_df["record_id"].astype(str).tolist(), labels_df["isFraud"].astype(int).tolist()))

    frames: dict[str, pd.DataFrame] = {}
    ys: dict[str, np.ndarray] = {}
    ts: dict[str, np.ndarray] = {}
    feature_names: list[str] | None = None

    for split_name in ("train", "val", "test"):
        pq_path = features_dir / f"{src_track}_{split_name}.parquet"
        if not pq_path.is_file():
            raise ConfigurationError(f"Missing PaySim feature Parquet: {pq_path}")
        df = pd.read_parquet(pq_path)
        for forbidden in ("isFraud", "isFlaggedFraud", "proxy_ground_truth"):
            if forbidden in df.columns:
                raise DataLeakageError(f"Forbidden label column '{forbidden}' found inside feature matrix.")

        if feature_names is None:
            all_feat_cols = [c for c in df.columns if c not in ("record_id", "source_row_index", "step")]
            if track == "paysim_tabular_only":
                gmap = get_feature_group_map(DatasetId.PAYSIM, all_feat_cols)
                feature_names = [c for c in all_feat_cols if gmap[c] == FeatureGroup.TABULAR_DOMAIN]
            else:
                feature_names = all_feat_cols

        rids = df["record_id"].astype(str).tolist()
        y_vals = [label_map[rid] for rid in rids]
        frames[split_name] = df[feature_names].astype(np.float64)
        ys[split_name] = np.asarray(y_vals, dtype=np.int64)
        ts[split_name] = df["step"].to_numpy(dtype=np.int64)

    assert feature_names is not None
    return LoadedSplitData(
        X_train=frames["train"],
        y_train=ys["train"],
        t_train=ts["train"],
        X_val=frames["val"],
        y_val=ys["val"],
        t_val=ts["val"],
        X_test=frames["test"],
        y_test=ys["test"],
        t_test=ts["test"],
        feature_names=feature_names,
        unknown_excluded_counts={"train": 0, "val": 0, "test": 0},
    )


def _load_elliptic_splits(
    processed_elliptic_dir: Path,
    track: str,
) -> LoadedSplitData:
    """Load strictly label-free Elliptic feature splits and exclude `"unknown"` from supervised loss.

    `"unknown"` nodes remain in causal topology during feature extraction, are NEVER converted
    to `"licit"`, and are excluded strictly during supervised training/calibration/evaluation.
    """
    if track not in ELLIPTIC_TRAINING_TRACKS:
        raise ConfigurationError(f"Unsupported Elliptic training track '{track}'.")
    features_dir = processed_elliptic_dir / "features"
    labels_path = processed_elliptic_dir / "labels_metadata.parquet"
    if not labels_path.is_file():
        raise ConfigurationError(f"Missing isolated Elliptic labels_metadata.parquet at {labels_path}.")

    labels_df = pd.read_parquet(labels_path, columns=["txId", "split", "proxy_ground_truth"])
    truth_map = dict(
        zip(labels_df["txId"].astype(str).tolist(), labels_df["proxy_ground_truth"].astype(str).tolist())
    )

    frames: dict[str, pd.DataFrame] = {}
    ys: dict[str, np.ndarray] = {}
    ts: dict[str, np.ndarray] = {}
    unknown_excluded: dict[str, int] = {}
    feature_names: list[str] | None = None

    for split_name in ("train", "val", "test"):
        pq_path = features_dir / f"{track}_{split_name}.parquet"
        if not pq_path.is_file():
            raise ConfigurationError(f"Missing Elliptic feature Parquet: {pq_path}")
        df = pd.read_parquet(pq_path)
        for forbidden in ("class", "raw_class", "proxy_ground_truth"):
            if forbidden in df.columns:
                raise DataLeakageError(f"Forbidden label column '{forbidden}' found inside feature matrix.")

        if feature_names is None:
            feature_names = [c for c in df.columns if c not in ("txId", "time_step")]

        truths = [truth_map[str(tid)] for tid in df["txId"].astype(str).tolist()]
        unknown_mask = np.asarray([t == "unknown" for t in truths], dtype=bool)
        unknown_excluded[split_name] = int(unknown_mask.sum())

        labeled_mask = np.asarray([t in {"illicit", "licit"} for t in truths], dtype=bool)
        labeled_df = df.loc[labeled_mask].reset_index(drop=True)
        y_vals = np.asarray([1 if truth_map[str(tid)] == "illicit" else 0 for tid in labeled_df["txId"].astype(str)], dtype=np.int64)

        frames[split_name] = labeled_df[feature_names].astype(np.float64)
        ys[split_name] = y_vals
        ts[split_name] = labeled_df["time_step"].to_numpy(dtype=np.int64)

    assert feature_names is not None
    return LoadedSplitData(
        X_train=frames["train"],
        y_train=ys["train"],
        t_train=ts["train"],
        X_val=frames["val"],
        y_val=ys["val"],
        t_val=ts["val"],
        X_test=frames["test"],
        y_test=ys["test"],
        t_test=ts["test"],
        feature_names=feature_names,
        unknown_excluded_counts=unknown_excluded,
    )


def _flatten_metrics_for_mlflow(prefix: str, metrics: dict[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key in ("pr_auc", "roc_auc", "brier_score", "ece", "f1_at_threshold", "precision_at_threshold", "recall_at_threshold"):
        val = metrics.get(key)
        if val is not None:
            flat[f"{prefix}_{key}"] = float(val)
    for fpr_k, val in (metrics.get("recall_at_fpr") or {}).items():
        if val is not None:
            tag = fpr_k.replace(".", "")
            flat[f"{prefix}_recall_fpr_{tag}"] = float(val)
    for k_budget, item in (metrics.get("precision_at_k") or {}).items():
        if isinstance(item, dict) and item.get("precision") is not None:
            flat[f"{prefix}_precision_at_{k_budget}"] = float(item["precision"])
    return flat


def _predict_binary_probs(estimator: Any, X_frame: pd.DataFrame) -> np.ndarray:
    arr = X_frame.to_numpy(dtype=np.float64)
    probs = estimator.predict_proba(arr)[:, 1]
    return np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)


def _save_and_log_run(
    *,
    experiment_name: str,
    run_name: str,
    dataset_id: DatasetId,
    feature_track: str,
    model_family: str,
    params: dict[str, Any],
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    drift_df: pd.DataFrame | None,
    global_shap: dict[str, Any] | None,
    artifacts_root: Path,
    model_obj: Any = None,
    calibrator_obj: ProbabilityCalibrator | None = None,
    feature_names: Sequence[str] = (),
    unknown_excluded_counts: dict[str, int] | None = None,
    update_latest_pointer: bool = False,
) -> dict[str, Any]:
    run_id = f"{dataset_id.value}_{feature_track}_{model_family}_{uuid.uuid4().hex[:8]}"
    bundle_dir = artifacts_root / "models" / dataset_id.value / run_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = mlflow.get_tracking_uri() or ""
    if not tracking_uri.startswith(("http://", "https://")):
        mlflow_artifacts_dir = (artifacts_root / "mlflow").resolve()
        mlflow_artifacts_dir.mkdir(parents=True, exist_ok=True)
        if mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(experiment_name, artifact_location=mlflow_artifacts_dir.as_uri())

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow_run_id = active_run.info.run_id
        clean_params = {
            "dataset_id": dataset_id.value,
            "feature_track": feature_track,
            "model_family": model_family,
            **{k: str(v) for k, v in params.items()},
        }
        mlflow.log_params(clean_params)

        log_scalars = {
            **_flatten_metrics_for_mlflow("val", val_metrics),
            **_flatten_metrics_for_mlflow("test", test_metrics),
        }
        if global_shap and "feature_group_shares" in global_shap:
            for gname, share in global_shap["feature_group_shares"].items():
                log_scalars[f"shap_share_{gname}"] = float(share)
            log_scalars["shap_max_additivity_error"] = float(global_shap["max_additivity_error"])
        if log_scalars:
            mlflow.log_metrics(log_scalars)

        if model_obj is not None:
            model_path = bundle_dir / "model.joblib"
            joblib.dump(model_obj, model_path)
            mlflow.log_artifact(str(model_path))
        if calibrator_obj is not None:
            cal_path = bundle_dir / "calibrator.joblib"
            joblib.dump(calibrator_obj, cal_path)
            mlflow.log_artifact(str(cal_path))

        if drift_df is not None and not drift_df.empty:
            drift_path = bundle_dir / "per_step_drift.csv"
            drift_df.to_csv(drift_path, index=False)
            mlflow.log_artifact(str(drift_path))

        if global_shap is not None:
            shap_path = bundle_dir / "global_shap.json"
            shap_path.write_text(json.dumps(global_shap, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(shap_path))

        metadata = {
            "run_id": run_id,
            "mlflow_run_id": mlflow_run_id,
            "dataset_id": dataset_id.value,
            "feature_track": feature_track,
            "model_family": model_family,
            "params": params,
            "feature_names": list(feature_names),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "global_shap": global_shap,
            "unknown_excluded_counts": unknown_excluded_counts or {},
            "bundle_dir": str(bundle_dir),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path = bundle_dir / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(meta_path))

    if update_latest_pointer:
        pointer_path = artifacts_root / "models" / dataset_id.value / f"latest_{feature_track}.json"
        pointer_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "mlflow_run_id": mlflow_run_id,
                    "dataset_id": dataset_id.value,
                    "feature_track": feature_track,
                    "model_family": model_family,
                    "bundle_dir": str(bundle_dir),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return metadata


def _train_xgb_with_calibration(
    data: LoadedSplitData,
    *,
    dataset_id: DatasetId,
    feature_track: str,
    models_cfg: dict[str, Any],
    datasets_cfg: dict[str, Any],
    experiment_name: str,
    artifacts_root: Path,
    n_estimators_override: int | None = None,
) -> dict[str, Any]:
    n_pos = int((data.y_train == 1).sum())
    n_neg = int((data.y_train == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"{dataset_id.value}/{feature_track}: train split needs both classes (pos={n_pos}, neg={n_neg})."
        )
    if len(np.unique(data.y_val)) < 2:
        raise ValueError(
            f"{dataset_id.value}/{feature_track}: val split needs both classes for early stopping and calibration."
        )

    seed = int(models_cfg.get("random_seed", 42))
    xgb_cfg = models_cfg["xgboost"]
    imb_cfg = models_cfg["imbalance"]
    scale_pos_weight = float(n_neg) / float(n_pos)
    n_estimators = int(n_estimators_override or xgb_cfg["n_estimators"])
    configured_mcw = int(xgb_cfg["min_child_weight"])
    subsample_frac = float(xgb_cfg["subsample"])
    # Approximate binary log-loss Hessian budget (0.25 per neg, 0.25 * spw per pos) so
    # tiny test/fixture folds don't stall at 0 splits, while full datasets keep configured_mcw.
    est_hessian = subsample_frac * (0.25 * float(n_neg) + 0.25 * float(n_pos) * scale_pos_weight)
    effective_mcw = min(configured_mcw, max(1, int(est_hessian // 6.0)))

    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=subsample_frac,
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        min_child_weight=effective_mcw,
        eval_metric=str(xgb_cfg["eval_metric"]),
        tree_method=str(xgb_cfg["tree_method"]),
        early_stopping_rounds=int(xgb_cfg["early_stopping_rounds"]),
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(
        data.X_train,
        data.y_train,
        eval_set=[(data.X_val, data.y_val)],
        verbose=False,
    )

    raw_val = np.clip(np.asarray(clf.predict_proba(data.X_val)[:, 1], dtype=np.float64), 0.0, 1.0)
    raw_test = np.clip(np.asarray(clf.predict_proba(data.X_test)[:, 1], dtype=np.float64), 0.0, 1.0)

    calibrator = ProbabilityCalibrator().fit(
        raw_val,
        data.y_val,
        splits=np.full(len(data.y_val), "val", dtype=object),
        methods=imb_cfg["calibration_methods"],
    )
    cal_val = calibrator.predict_proba(raw_val)
    cal_test = calibrator.predict_proba(raw_test)

    fixed_fprs = tuple(float(x) for x in imb_cfg["fixed_fpr_targets"])
    top_k_budgets = tuple(int(x) for x in imb_cfg["top_k_budgets"])

    val_metrics = evaluate_binary_predictions(
        data.y_val,
        cal_val,
        threshold=calibrator.decision_threshold,
        is_probability=True,
        fixed_fpr_targets=fixed_fprs,
        top_k_budgets=top_k_budgets,
    )
    test_metrics = evaluate_binary_predictions(
        data.y_test,
        cal_test,
        threshold=calibrator.decision_threshold,
        is_probability=True,
        fixed_fpr_targets=fixed_fprs,
        top_k_budgets=top_k_budgets,
    )
    drift_df = evaluate_per_timestep(
        data.y_test,
        cal_test,
        data.t_test,
        threshold=calibrator.decision_threshold,
        is_probability=True,
    )

    shap_sample = data.X_test.iloc[: min(500, len(data.X_test))]
    global_shap = compute_global_shap_summary(
        clf,
        shap_sample,
        dataset_id=dataset_id,
        top_k=min(25, len(data.feature_names)),
    )

    try:
        best_iter = int(clf.best_iteration)
    except AttributeError:
        best_iter = n_estimators - 1

    splits_cfg = datasets_cfg[dataset_id.value]["splits"]
    params = {
        "random_seed": seed,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "n_estimators": n_estimators,
        "best_iteration": best_iter,
        "max_depth": int(xgb_cfg["max_depth"]),
        "learning_rate": float(xgb_cfg["learning_rate"]),
        "min_child_weight": effective_mcw,
        "configured_min_child_weight": configured_mcw,
        "calibration_method": calibrator.best_method,
        "decision_threshold": round(calibrator.decision_threshold, 6),
        "train_cutoff": int(splits_cfg["train_end_step"]),
        "val_cutoff": int(splits_cfg["val_end_step"]),
        "feature_count": len(data.feature_names),
        "train_pos": n_pos,
        "train_neg": n_neg,
    }
    return _save_and_log_run(
        experiment_name=experiment_name,
        run_name=f"{feature_track}__xgboost",
        dataset_id=dataset_id,
        feature_track=feature_track,
        model_family="xgboost",
        params=params,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        drift_df=drift_df,
        global_shap=global_shap,
        artifacts_root=artifacts_root,
        model_obj=clf,
        calibrator_obj=calibrator,
        feature_names=data.feature_names,
        unknown_excluded_counts=data.unknown_excluded_counts,
        update_latest_pointer=True,
    )


def _train_baseline_family(
    data: LoadedSplitData,
    *,
    dataset_id: DatasetId,
    feature_track: str,
    model_family: str,
    models_cfg: dict[str, Any],
    datasets_cfg: dict[str, Any],
    experiment_name: str,
    artifacts_root: Path,
) -> dict[str, Any]:
    seed = int(models_cfg.get("random_seed", 42))
    imb_cfg = models_cfg["imbalance"]
    fixed_fprs = tuple(float(x) for x in imb_cfg["fixed_fpr_targets"])
    top_k_budgets = tuple(int(x) for x in imb_cfg["top_k_budgets"])
    splits_cfg = datasets_cfg[dataset_id.value]["splits"]
    train_splits = np.full(len(data.y_train), "train", dtype=object)

    if model_family == "logistic_regression":
        lr_cfg = models_cfg["baselines"]["logistic_regression"]
        est = train_logistic_regression(
            data.X_train.to_numpy(dtype=np.float64),
            data.y_train,
            splits=train_splits,
            max_iter=int(lr_cfg["max_iter"]),
            solver=str(lr_cfg["solver"]),
            random_state=seed,
        )
        raw_val = _predict_binary_probs(est, data.X_val)
        raw_test = _predict_binary_probs(est, data.X_test)
        calibrator = ProbabilityCalibrator().fit(
            raw_val,
            data.y_val,
            splits=np.full(len(data.y_val), "val", dtype=object),
            methods=imb_cfg["calibration_methods"],
        )
        cal_val = calibrator.predict_proba(raw_val)
        cal_test = calibrator.predict_proba(raw_test)
        val_m = evaluate_binary_predictions(
            data.y_val, cal_val, threshold=calibrator.decision_threshold, is_probability=True,
            fixed_fpr_targets=fixed_fprs, top_k_budgets=top_k_budgets,
        )
        test_m = evaluate_binary_predictions(
            data.y_test, cal_test, threshold=calibrator.decision_threshold, is_probability=True,
            fixed_fpr_targets=fixed_fprs, top_k_budgets=top_k_budgets,
        )
        drift_df = evaluate_per_timestep(
            data.y_test, cal_test, data.t_test, threshold=calibrator.decision_threshold, is_probability=True
        )
        params = {
            "random_seed": seed,
            "calibration_method": calibrator.best_method,
            "decision_threshold": round(calibrator.decision_threshold, 6),
            "train_cutoff": int(splits_cfg["train_end_step"]),
            "val_cutoff": int(splits_cfg["val_end_step"]),
        }
        return _save_and_log_run(
            experiment_name=experiment_name,
            run_name=f"{feature_track}__logistic_regression",
            dataset_id=dataset_id,
            feature_track=feature_track,
            model_family="logistic_regression",
            params=params,
            val_metrics=val_m,
            test_metrics=test_m,
            drift_df=drift_df,
            global_shap=None,
            artifacts_root=artifacts_root,
            model_obj=est,
            calibrator_obj=calibrator,
            feature_names=data.feature_names,
            unknown_excluded_counts=data.unknown_excluded_counts,
        )

    if model_family == "random_forest":
        est = train_random_forest(
            data.X_train.to_numpy(dtype=np.float64),
            data.y_train,
            splits=train_splits,
            random_state=seed,
        )
        raw_val = _predict_binary_probs(est, data.X_val)
        raw_test = _predict_binary_probs(est, data.X_test)
        calibrator = ProbabilityCalibrator().fit(
            raw_val,
            data.y_val,
            splits=np.full(len(data.y_val), "val", dtype=object),
            methods=imb_cfg["calibration_methods"],
        )
        cal_val = calibrator.predict_proba(raw_val)
        cal_test = calibrator.predict_proba(raw_test)
        val_m = evaluate_binary_predictions(
            data.y_val, cal_val, threshold=calibrator.decision_threshold, is_probability=True,
            fixed_fpr_targets=fixed_fprs, top_k_budgets=top_k_budgets,
        )
        test_m = evaluate_binary_predictions(
            data.y_test, cal_test, threshold=calibrator.decision_threshold, is_probability=True,
            fixed_fpr_targets=fixed_fprs, top_k_budgets=top_k_budgets,
        )
        drift_df = evaluate_per_timestep(
            data.y_test, cal_test, data.t_test, threshold=calibrator.decision_threshold, is_probability=True
        )
        params = {
            "random_seed": seed,
            "calibration_method": calibrator.best_method,
            "decision_threshold": round(calibrator.decision_threshold, 6),
            "train_cutoff": int(splits_cfg["train_end_step"]),
            "val_cutoff": int(splits_cfg["val_end_step"]),
        }
        return _save_and_log_run(
            experiment_name=experiment_name,
            run_name=f"{feature_track}__random_forest",
            dataset_id=dataset_id,
            feature_track=feature_track,
            model_family="random_forest",
            params=params,
            val_metrics=val_m,
            test_metrics=test_m,
            drift_df=drift_df,
            global_shap=None,
            artifacts_root=artifacts_root,
            model_obj=est,
            calibrator_obj=calibrator,
            feature_names=data.feature_names,
            unknown_excluded_counts=data.unknown_excluded_counts,
        )

    if model_family == "isolation_forest":
        iso_model, train_ref = train_isolation_forest(
            data.X_train.to_numpy(dtype=np.float64),
            splits=train_splits,
            random_state=seed,
        )
        val_scores = score_isolation_forest(iso_model, train_ref, data.X_val.to_numpy(dtype=np.float64))["anomaly_score"]
        test_scores = score_isolation_forest(iso_model, train_ref, data.X_test.to_numpy(dtype=np.float64))["anomaly_score"]
        # Unsupervised anomaly score in [0, 100], explicitly NOT a calibrated probability
        val_m = evaluate_binary_predictions(
            data.y_val, val_scores, threshold=85.0, is_probability=False,
            fixed_fpr_targets=fixed_fprs, top_k_budgets=top_k_budgets,
        )
        test_m = evaluate_binary_predictions(
            data.y_test, test_scores, threshold=85.0, is_probability=False,
            fixed_fpr_targets=fixed_fprs, top_k_budgets=top_k_budgets,
        )
        drift_df = evaluate_per_timestep(
            data.y_test, test_scores, data.t_test, threshold=85.0, is_probability=False
        )
        return _save_and_log_run(
            experiment_name=experiment_name,
            run_name=f"{feature_track}__isolation_forest",
            dataset_id=dataset_id,
            feature_track=feature_track,
            model_family="isolation_forest",
            params={"random_seed": seed, "unsupervised": True, "score_semantics": "anomaly_score_0_100"},
            val_metrics=val_m,
            test_metrics=test_m,
            drift_df=drift_df,
            global_shap=None,
            artifacts_root=artifacts_root,
            model_obj={"model": iso_model, "train_decision_reference": train_ref},
            feature_names=data.feature_names,
            unknown_excluded_counts=data.unknown_excluded_counts,
        )

    raise ConfigurationError(f"Unsupported baseline model family '{model_family}'.")


def run_paysim_training_suite(
    *,
    processed_paysim_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    settings: Settings | None = None,
    tracking_uri: str | None = None,
    n_estimators_override: int | None = None,
) -> list[dict[str, Any]]:
    """Train all PaySim models, ablation tracks, Rule Baseline, and Isolation Forest."""
    active = settings or get_settings()
    models_cfg = active.load_yaml_config("models.yaml")
    datasets_cfg = active.load_yaml_config("datasets.yaml")
    ps_dir = processed_paysim_dir or (active.resolve_path(active.data_processed_dir) / "paysim")
    art_dir = artifacts_dir or active.resolve_path(active.data_artifacts_dir)

    mlflow.set_tracking_uri(tracking_uri or resolve_mlflow_tracking_uri(active))
    experiment_name = active.mlflow_experiment_paysim

    runs: list[dict[str, Any]] = []

    # 1. Separate Rule Baseline (`isFlaggedFraud` strictly from labels_metadata.parquet)
    labels_df = pd.read_parquet(ps_dir / "labels_metadata.parquet")
    rule_val = evaluate_paysim_rule_baseline(labels_df, split="val")
    rule_test = evaluate_paysim_rule_baseline(labels_df, split="test")
    runs.append(
        _save_and_log_run(
            experiment_name=experiment_name,
            run_name="paysim_rule_isFlaggedFraud",
            dataset_id=DatasetId.PAYSIM,
            feature_track="rule_isFlaggedFraud_only",
            model_family="rule_baseline",
            params={"rule_column": "isFlaggedFraud", "ml_feature_excluded": True},
            val_metrics=rule_val,
            test_metrics=rule_test,
            drift_df=None,
            global_shap=None,
            artifacts_root=art_dir,
        )
    )

    # 2. Controlled ablation tracks for XGBoost
    loaded_tracks: dict[str, LoadedSplitData] = {}
    for track in PAYSIM_TRAINING_TRACKS:
        loaded = _load_paysim_splits(ps_dir, track)
        loaded_tracks[track] = loaded
        runs.append(
            _train_xgb_with_calibration(
                loaded,
                dataset_id=DatasetId.PAYSIM,
                feature_track=track,
                models_cfg=models_cfg,
                datasets_cfg=datasets_cfg,
                experiment_name=experiment_name,
                artifacts_root=art_dir,
                n_estimators_override=n_estimators_override,
            )
        )

    # 3. Baselines & Unsupervised Anomaly Detector on primary causal track
    primary = loaded_tracks["paysim_pre_tx_causal"]
    for family in ("logistic_regression", "random_forest", "isolation_forest"):
        runs.append(
            _train_baseline_family(
                primary,
                dataset_id=DatasetId.PAYSIM,
                feature_track="paysim_pre_tx_causal",
                model_family=family,
                models_cfg=models_cfg,
                datasets_cfg=datasets_cfg,
                experiment_name=experiment_name,
                artifacts_root=art_dir,
            )
        )

    summary_path = art_dir / "models" / DatasetId.PAYSIM.value / "experiments_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    return runs


def run_elliptic_training_suite(
    *,
    processed_elliptic_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    settings: Settings | None = None,
    tracking_uri: str | None = None,
    n_estimators_override: int | None = None,
) -> list[dict[str, Any]]:
    """Train Elliptic ablation tracks (strictly excluding `"unknown"` from supervised loss)."""
    active = settings or get_settings()
    models_cfg = active.load_yaml_config("models.yaml")
    datasets_cfg = active.load_yaml_config("datasets.yaml")
    el_dir = processed_elliptic_dir or (active.resolve_path(active.data_processed_dir) / "elliptic")
    art_dir = artifacts_dir or active.resolve_path(active.data_artifacts_dir)

    mlflow.set_tracking_uri(tracking_uri or resolve_mlflow_tracking_uri(active))
    experiment_name = active.mlflow_experiment_elliptic

    runs: list[dict[str, Any]] = []
    loaded_tracks: dict[str, LoadedSplitData] = {}
    for track in ELLIPTIC_TRAINING_TRACKS:
        loaded = _load_elliptic_splits(el_dir, track)
        loaded_tracks[track] = loaded
        runs.append(
            _train_xgb_with_calibration(
                loaded,
                dataset_id=DatasetId.ELLIPTIC,
                feature_track=track,
                models_cfg=models_cfg,
                datasets_cfg=datasets_cfg,
                experiment_name=experiment_name,
                artifacts_root=art_dir,
                n_estimators_override=n_estimators_override,
            )
        )

    for track_name, family in (
        ("elliptic_local_only", "logistic_regression"),
        ("elliptic_full_causal", "logistic_regression"),
        ("elliptic_full_causal", "random_forest"),
    ):
        runs.append(
            _train_baseline_family(
                loaded_tracks[track_name],
                dataset_id=DatasetId.ELLIPTIC,
                feature_track=track_name,
                model_family=family,
                models_cfg=models_cfg,
                datasets_cfg=datasets_cfg,
                experiment_name=experiment_name,
                artifacts_root=art_dir,
            )
        )

    summary_path = art_dir / "models" / DatasetId.ELLIPTIC.value / "experiments_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    return runs


def load_trained_bundle(
    dataset_id: DatasetId,
    feature_track: str,
    *,
    artifacts_dir: Path | None = None,
    run_id: str | None = None,
    settings: Settings | None = None,
) -> tuple[xgb.XGBClassifier, ProbabilityCalibrator, dict[str, Any]]:
    """Load persisted calibrated XGBoost model, ProbabilityCalibrator, and run metadata."""
    active = settings or get_settings()
    art_dir = artifacts_dir or active.resolve_path(active.data_artifacts_dir)
    ds_models_dir = art_dir / "models" / dataset_id.value

    if run_id is not None:
        bundle_dir = ds_models_dir / run_id
    else:
        pointer_path = ds_models_dir / f"latest_{feature_track}.json"
        if not pointer_path.is_file():
            raise ConfigurationError(
                f"No trained bundle found for {dataset_id.value}/{feature_track} at {pointer_path}. "
                "Run `python scripts/run_training.py` first."
            )
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        bundle_dir = Path(pointer["bundle_dir"])
        if not bundle_dir.is_dir():
            bundle_dir = ds_models_dir / pointer["run_id"]

    meta_path = bundle_dir / "metadata.json"
    if not meta_path.is_file():
        raise ConfigurationError(f"Missing model bundle metadata.json in {bundle_dir}.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    model = joblib.load(bundle_dir / "model.joblib")
    calibrator = joblib.load(bundle_dir / "calibrator.joblib")
    return model, calibrator, metadata
