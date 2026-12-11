"""Zero-fabrication imbalance-aware evaluation and per-timestep drift metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from ml.calibration import expected_calibration_error


def recall_at_fixed_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fpr_target: float,
) -> float | None:
    """Compute highest achievable recall with empirical false positive rate `<= fpr_target`."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_arr)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_arr, s_arr)
    valid = fpr <= fpr_target + 1e-12
    if not valid.any():
        return 0.0
    return float(np.max(tpr[valid]))


def precision_at_top_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int,
) -> tuple[float | None, int]:
    """Compute precision within top `min(k, N)` highest-scoring records."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(y_score, dtype=np.float64)
    n = len(y_arr)
    if n == 0:
        return None, 0
    k_eff = min(k, n)
    order = np.argsort(-s_arr, kind="mergesort")[:k_eff]
    prec = float(y_arr[order].sum()) / float(k_eff)
    return prec, k_eff


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.5,
    is_probability: bool = True,
    fixed_fpr_targets: Sequence[float] = (0.005, 0.01, 0.02),
    top_k_budgets: Sequence[int] = (50, 100, 250),
) -> dict[str, Any]:
    """Compute imbalance-aware evaluation metrics handling single-class slices gracefully."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(y_score, dtype=np.float64)
    if len(y_arr) != len(s_arr):
        raise ValueError("y_true and y_score must have matching lengths.")
    if not np.isfinite(s_arr).all():
        raise ValueError("y_score contains NaN or Inf values.")

    n = int(len(y_arr))
    pos_count = int((y_arr == 1).sum())
    neg_count = int((y_arr == 0).sum())
    pos_rate = (float(pos_count) / float(n)) if n > 0 else 0.0

    preds = (s_arr >= threshold).astype(np.int64)
    tp = int(((preds == 1) & (y_arr == 1)).sum())
    fp = int(((preds == 1) & (y_arr == 0)).sum())
    tn = int(((preds == 0) & (y_arr == 0)).sum())
    fn = int(((preds == 0) & (y_arr == 1)).sum())

    precision_thr = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall_thr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1_thr = (
        float(2.0 * tp / (2 * tp + fp + fn))
        if (2 * tp + fp + fn) > 0
        else 0.0
    )

    p_at_k: dict[str, dict[str, float | int | None]] = {}
    for k in top_k_budgets:
        prec_val, k_eff = precision_at_top_k(y_arr, s_arr, int(k))
        p_at_k[str(k)] = {"precision": prec_val, "evaluated_k": k_eff}

    if pos_count == 0 or neg_count == 0:
        return {
            "status": "skipped_single_class",
            "is_probability": is_probability,
            "n_samples": n,
            "pos_count": pos_count,
            "neg_count": neg_count,
            "pos_rate": pos_rate,
            "threshold": float(threshold),
            "pr_auc": None,
            "roc_auc": None,
            "brier_score": None,
            "ece": None,
            "f1_at_threshold": f1_thr if pos_count > 0 else None,
            "precision_at_threshold": precision_thr if (tp + fp) > 0 else None,
            "recall_at_threshold": recall_thr if pos_count > 0 else None,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "recall_at_fpr": {f"{t:.4f}": None for t in fixed_fpr_targets},
            "precision_at_k": p_at_k,
        }

    pr_auc = float(average_precision_score(y_arr, s_arr))
    roc_auc = float(roc_auc_score(y_arr, s_arr))
    brier = float(brier_score_loss(y_arr, np.clip(s_arr, 0.0, 1.0))) if is_probability else None
    ece = (
        expected_calibration_error(y_arr, np.clip(s_arr, 0.0, 1.0))
        if is_probability
        else None
    )

    r_at_fpr = {
        f"{float(target):.4f}": recall_at_fixed_fpr(y_arr, s_arr, float(target))
        for target in fixed_fpr_targets
    }

    return {
        "status": "ok",
        "is_probability": is_probability,
        "n_samples": n,
        "pos_count": pos_count,
        "neg_count": neg_count,
        "pos_rate": pos_rate,
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        "ece": ece,
        "f1_at_threshold": f1_thr,
        "precision_at_threshold": precision_thr,
        "recall_at_threshold": recall_thr,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "recall_at_fpr": r_at_fpr,
        "precision_at_k": p_at_k,
    }


def evaluate_per_timestep(
    y_true: np.ndarray,
    y_score: np.ndarray,
    temporal_index: Sequence[int] | np.ndarray,
    *,
    threshold: float = 0.5,
    is_probability: bool = True,
) -> pd.DataFrame:
    """Compute step-by-step evaluation table (PaySim `step` / Elliptic `time_step`)."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(y_score, dtype=np.float64)
    t_arr = np.asarray(temporal_index, dtype=np.int64)
    if not (len(y_arr) == len(s_arr) == len(t_arr)):
        raise ValueError("y_true, y_score, and temporal_index must have equal lengths.")

    rows: list[dict[str, Any]] = []
    for step_val in sorted(int(v) for v in np.unique(t_arr)):
        mask = t_arr == step_val
        res = evaluate_binary_predictions(
            y_arr[mask],
            s_arr[mask],
            threshold=threshold,
            is_probability=is_probability,
            fixed_fpr_targets=(0.01,),
            top_k_budgets=(50,),
        )
        rows.append(
            {
                "temporal_index": step_val,
                "n_samples": res["n_samples"],
                "pos_count": res["pos_count"],
                "neg_count": res["neg_count"],
                "pos_rate": round(res["pos_rate"], 6),
                "pr_auc": res["pr_auc"],
                "roc_auc": res["roc_auc"],
                "f1_at_threshold": res["f1_at_threshold"],
                "brier_score": res["brier_score"],
                "status": res["status"],
            }
        )
    return pd.DataFrame(rows)
