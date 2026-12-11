"""Deterministic stratified bootstrap confidence intervals for persisted test predictions.

Confidence intervals are computed from persisted out-of-sample scores (never from training data),
so the intervals describe test-set sampling variability only. Resampling is stratified by class and
seeded, which keeps rare-positive slices stable and makes the output byte-reproducible.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from ml.calibration import expected_calibration_error

DEFAULT_N_RESAMPLES = 1_000
DEFAULT_SEED = 42
DEFAULT_ALPHA = 0.05


def _f1_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(((y_pred == 1) & (y_true == 1)).sum())
    fp = float(((y_pred == 1) & (y_true == 0)).sum())
    fn = float(((y_pred == 0) & (y_true == 1)).sum())
    denom = 2.0 * tp + fp + fn
    return float(2.0 * tp / denom) if denom > 0.0 else 0.0


def _stratified_resample_indices(y_true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample positives and negatives independently, preserving each class count."""
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    parts: list[np.ndarray] = []
    if pos_idx.size:
        parts.append(rng.choice(pos_idx, size=pos_idx.size, replace=True))
    if neg_idx.size:
        parts.append(rng.choice(neg_idx, size=neg_idx.size, replace=True))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _interval(samples: list[float], point: float | None, alpha: float) -> dict[str, Any]:
    if not samples:
        return {"point": point, "ci_low": None, "ci_high": None, "n_resamples": 0}
    low, high = np.percentile(np.asarray(samples, dtype=np.float64), [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "point": point,
        "ci_low": round(float(low), 6),
        "ci_high": round(float(high), 6),
        "n_resamples": len(samples),
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    *,
    is_probability: bool,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, dict[str, Any]]:
    """Compute seeded 95% percentile CIs for PR-AUC, F1 @ threshold, and ECE.

    F1 uses the persisted thresholded `y_pred` labels, so the interval reflects test-set sampling
    variability at the recorded operating point rather than a re-tuned threshold.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(y_score, dtype=np.float64)
    p_arr = np.asarray(y_pred, dtype=np.int64)
    if not (len(y_arr) == len(s_arr) == len(p_arr)):
        raise ValueError("y_true, y_score, and y_pred must have matching lengths.")
    if y_arr.size and not (np.unique(y_arr).size == 2):
        raise ValueError("Bootstrap CIs require both positive and negative test labels.")

    point_pr = float(average_precision_score(y_arr, s_arr)) if y_arr.size else None
    point_f1 = _f1_from_predictions(y_arr, p_arr) if y_arr.size else None
    point_ece = (
        float(expected_calibration_error(y_arr, np.clip(s_arr, 0.0, 1.0))) if (y_arr.size and is_probability) else None
    )

    pr_samples: list[float] = []
    f1_samples: list[float] = []
    ece_samples: list[float] = []

    rng = np.random.default_rng(seed)
    for _ in range(int(n_resamples)):
        idx = _stratified_resample_indices(y_arr, rng)
        if idx.size == 0:
            continue
        yb = y_arr[idx]
        if np.unique(yb).size < 2:
            continue
        sb = s_arr[idx]
        pr_samples.append(float(average_precision_score(yb, sb)))
        f1_samples.append(_f1_from_predictions(yb, p_arr[idx]))
        if is_probability:
            ece_samples.append(float(expected_calibration_error(yb, np.clip(sb, 0.0, 1.0))))

    return {
        "pr_auc": _interval(pr_samples, point_pr, alpha),
        "f1": _interval(f1_samples, point_f1, alpha),
        "ece": _interval(ece_samples, point_ece, alpha),
        "n_samples": int(y_arr.size),
        "pos_count": int((y_arr == 1).sum()),
        "seed": int(seed),
        "alpha": float(alpha),
    }
