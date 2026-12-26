"""Exact SHAP TreeExplainer engine with log-odds additivity verification."""

from __future__ import annotations

import threading

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from core.exceptions import ShapAdditivityError
from ml.model_cache import get_model_info, get_shap_cache_entry, set_shap_cache_entry
from domain.contracts import ShapFeatureAttribution
from domain.enums import DatasetId
from features.feature_registry import get_feature_metadata
_SHAP_USE_LOCK = threading.RLock()


from xai.feature_translator import (
    compute_graph_contribution_ratio,
    compute_group_shap_breakdown,
    translate_top_attributions,
)


@dataclass(frozen=True)
class BatchShapResult:
    """Structured batch TreeSHAP explanations verified for exact log-odds additivity."""

    base_value: float
    shap_values: np.ndarray
    raw_margins: np.ndarray
    max_additivity_error: float
    per_record_attributions: list[list[ShapFeatureAttribution]]
    per_record_graph_ratios: list[float]


def create_xgb_tree_explainer(model: xgb.XGBClassifier) -> shap.TreeExplainer:
    """Construct exact path-dependent TreeExplainer over an XGBoost binary classifier."""
    return shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")


def get_cached_tree_explainer(
    model: xgb.XGBClassifier,
    dataset_id: DatasetId,
    feature_names: Sequence[str],
    *,
    run_id: str | None = None,
    model_digest: str | None = None,
) -> shap.TreeExplainer:
    """Return a cached TreeExplainer, isolated by dataset, run, digest, and features."""
    info = get_model_info(model)
    if run_id is None and info is not None:
        run_id = info[1]
    if model_digest is None and info is not None:
        model_digest = info[2]
    if run_id is None:
        run_id = f"id:{id(model)}"
    if model_digest is None:
        model_digest = f"id:{id(model)}"
    cache_key = (
        getattr(dataset_id, "value", str(dataset_id)),
        str(run_id),
        str(model_digest),
        tuple(feature_names),
    )
    cached = get_shap_cache_entry(cache_key)
    if cached is not None:
        return cached

    # Hold the cache lock while constructing so concurrent callers cannot build
    # duplicate explainers or corrupt the LRU.
    from ml.model_cache import _shap_cache_lock

    with _shap_cache_lock:
        cached = get_shap_cache_entry(cache_key)
        if cached is not None:
            return cached
        explainer = create_xgb_tree_explainer(model)
        set_shap_cache_entry(cache_key, explainer)
        return explainer


def _normalize_expected_value(expected_value: Any) -> float:
    arr = np.asarray(expected_value, dtype=np.float64).reshape(-1)
    if len(arr) == 0:
        raise ValueError("TreeExplainer returned empty expected_value.")
    val = float(arr[-1])
    if not np.isfinite(val):
        raise ValueError(f"TreeExplainer expected_value is not finite: {val}")
    return val


def _normalize_shap_array(raw_shap: Any, expected_rows: int, expected_cols: int) -> np.ndarray:
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    if arr.shape != (expected_rows, expected_cols):
        raise ValueError(
            f"Unexpected SHAP output shape {arr.shape}; expected ({expected_rows}, {expected_cols})."
        )
    if not np.isfinite(arr).all():
        raise ValueError("TreeExplainer returned NaN or Inf SHAP values.")
    return arr


def _compute_raw_margins(
    model: xgb.XGBClassifier,
    X_frame: pd.DataFrame,
) -> np.ndarray:
    booster = model.get_booster()
    booster_names = booster.feature_names
    dmatrix = (
        xgb.DMatrix(X_frame)
        if booster_names is None or list(booster_names) == list(X_frame.columns)
        else xgb.DMatrix(X_frame.to_numpy(dtype=np.float64))
    )
    predict_kwargs: dict[str, Any] = {"output_margin": True}
    try:
        best_iter = model.best_iteration
    except AttributeError:
        best_iter = None
    if best_iter is not None:
        predict_kwargs["iteration_range"] = (0, int(best_iter) + 1)
    margins = np.asarray(booster.predict(dmatrix, **predict_kwargs), dtype=np.float64).reshape(-1)
    if not np.isfinite(margins).all():
        raise ValueError("XGBoost raw margins contain NaN or Inf values.")
    return margins


def assert_shap_additivity(
    base_value: float,
    shap_values: np.ndarray,
    raw_margins: np.ndarray,
    *,
    tol: float = 1e-4,
) -> float:
    """Assert `abs(base_value + sum(all_shap) - raw_model_margin) < tol` across every row."""
    reconstructed = float(base_value) + np.sum(shap_values, axis=1)
    max_err = float(np.max(np.abs(reconstructed - raw_margins)))
    if max_err >= tol:
        raise ShapAdditivityError(
            f"SHAP log-odds additivity check failed: max_err={max_err:.6g} >= tol={tol:.6g}."
        )
    return max_err


def explain_xgboost_batch(
    model: xgb.XGBClassifier,
    X_df: pd.DataFrame,
    dataset_id: DatasetId,
    *,
    top_k: int = 10,
    tol: float = 1e-4,
    explainer: shap.TreeExplainer | None = None,
) -> BatchShapResult:
    """Compute exact TreeSHAP explanations with additivity verification and group ratios."""
    if X_df.empty:
        raise ValueError("Cannot compute SHAP explanations on an empty DataFrame.")

    feature_names = list(X_df.columns)
    if explainer is None:
        active_explainer = get_cached_tree_explainer(model, dataset_id, feature_names)
    else:
        active_explainer = explainer
    # Run shap_values() first: shap updates TreeExplainer.expected_value from XGBoost tree metadata during call.
    # TreeExplainer is not assumed to be thread-safe; hold a lock while using it.
    with _SHAP_USE_LOCK:
        raw_shap = active_explainer.shap_values(X_df)
        base_value = _normalize_expected_value(active_explainer.expected_value)
    shap_arr = _normalize_shap_array(raw_shap, expected_rows=len(X_df), expected_cols=len(feature_names))
    raw_margins = _compute_raw_margins(model, X_df)
    max_err = assert_shap_additivity(base_value, shap_arr, raw_margins, tol=tol)

    per_record_attrs: list[list[ShapFeatureAttribution]] = []
    per_record_ratios: list[float] = []
    raw_matrix = X_df.to_numpy(dtype=np.float64)

    for row_idx in range(len(X_df)):
        row_shap = shap_arr[row_idx].tolist()
        row_raw = raw_matrix[row_idx].tolist()
        attrs = translate_top_attributions(
            dataset_id=dataset_id,
            feature_names=feature_names,
            raw_values=row_raw,
            shap_values=row_shap,
            top_k=top_k,
        )
        ratio = compute_graph_contribution_ratio(
            dataset_id=dataset_id,
            feature_names=feature_names,
            shap_values=row_shap,
        )
        per_record_attrs.append(attrs)
        per_record_ratios.append(ratio)

    return BatchShapResult(
        base_value=base_value,
        shap_values=shap_arr,
        raw_margins=raw_margins,
        max_additivity_error=max_err,
        per_record_attributions=per_record_attrs,
        per_record_graph_ratios=per_record_ratios,
    )


def compute_global_shap_summary(
    model: xgb.XGBClassifier,
    X_sample_df: pd.DataFrame,
    dataset_id: DatasetId,
    *,
    top_k: int = 25,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Summarize global mean(|SHAP|) feature importance, group shares, and additivity error."""
    batch = explain_xgboost_batch(
        model,
        X_sample_df,
        dataset_id=dataset_id,
        top_k=min(top_k, len(X_sample_df.columns)),
        tol=tol,
    )
    feature_names = list(X_sample_df.columns)
    mean_abs = np.mean(np.abs(batch.shap_values), axis=0)
    group_shares = compute_group_shap_breakdown(
        dataset_id=dataset_id,
        feature_names=feature_names,
        mean_abs_shap=mean_abs.tolist(),
    )

    ranked_indices = np.argsort(-mean_abs, kind="mergesort")[:top_k]
    top_features: list[dict[str, Any]] = []
    for idx in ranked_indices.tolist():
        fname = feature_names[idx]
        meta = get_feature_metadata(dataset_id, fname)
        top_features.append(
            {
                "feature_name": fname,
                "display_label": meta.display_label,
                "feature_group": meta.feature_group.value,
                "is_anonymized": meta.is_anonymized,
                "mean_abs_shap": round(float(mean_abs[idx]), 6),
            }
        )

    return {
        "sample_count": int(len(X_sample_df)),
        "share_scope": "all_features",
        "base_value": round(batch.base_value, 6),
        "max_additivity_error": batch.max_additivity_error,
        "feature_group_shares": group_shares,
        "top_features": top_features,
    }
