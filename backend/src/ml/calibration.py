"""Validation-only probability calibration, threshold tuning, risk-tier mapping, and anomaly score utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from core.exceptions import DataLeakageError
from domain.enums import RiskTier

DEFAULT_RISK_TIERS: dict[str, float] = {
    "low_max": 35.0,
    "medium_max": 65.0,
    "high_max": 85.0,
}


def validate_val_only_fit(splits: Sequence[str] | np.ndarray, *, context: str = "calibration") -> None:
    """Strictly forbid fitting calibrators or thresholds on any non-validation split."""
    split_vals = {str(s) for s in splits}
    if not split_vals:
        raise ValueError(f"{context}: splits cannot be empty.")
    non_val = split_vals - {"val"}
    if non_val:
        raise DataLeakageError(
            f"{context} must fit strictly on 'val' split only; received forbidden split(s): {sorted(non_val)}."
        )


def _clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Probabilities contain NaN or Inf values.")
    return np.clip(arr, eps, 1.0 - eps)


def _to_logit(probs: np.ndarray) -> np.ndarray:
    clipped = _clip_probs(probs)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute empirical Expected Calibration Error (ECE) over uniform `[0, 1]` probability bins."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_arr) == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")
    if not np.isfinite(p_arr).all():
        raise ValueError("Cannot compute ECE with non-finite probabilities.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_arr))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr > lo) & (p_arr <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y_arr[mask].mean())
        conf = float(p_arr[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def select_f1_threshold(
    probs_val: np.ndarray,
    y_val: np.ndarray,
    *,
    splits: Sequence[str] | np.ndarray,
) -> tuple[float, float]:
    """Select optimal classification threshold strictly on Validation split maximizing F1."""
    validate_val_only_fit(splits, context="threshold tuning")
    y_arr = np.asarray(y_val, dtype=np.int64)
    p_arr = np.asarray(probs_val, dtype=np.float64)
    if len(y_arr) != len(p_arr):
        raise ValueError("probs_val and y_val must share identical length.")
    if len(np.unique(y_arr)) < 2:
        raise ValueError("Validation threshold tuning requires both positive and negative classes.")

    unique_probs = np.unique(p_arr)
    if len(unique_probs) > 250:
        candidates = np.unique(np.quantile(p_arr, np.linspace(0.01, 0.99, 199)))
    else:
        candidates = unique_probs

    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        preds = (p_arr >= thr).astype(np.int64)
        tp = int(((preds == 1) & (y_arr == 1)).sum())
        fp = int(((preds == 1) & (y_arr == 0)).sum())
        fn = int(((preds == 0) & (y_arr == 1)).sum())
        denom = (2 * tp) + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if (f1 > best_f1) or (abs(f1 - best_f1) <= 1e-12 and abs(float(thr) - 0.5) < abs(best_thr - 0.5)):
            best_f1 = float(f1)
            best_thr = float(thr)
    return best_thr, best_f1


class ProbabilityCalibrator:
    """Validation-only calibrator choosing best of Isotonic Regression and Platt Scaling."""

    def __init__(self) -> None:
        self.best_method: str | None = None
        self._estimator: IsotonicRegression | LogisticRegression | None = None
        self.validation_metrics: dict[str, dict[str, float]] = {}
        self.decision_threshold: float = 0.5
        self.validation_f1_at_threshold: float = 0.0

    def fit(
        self,
        raw_probs_val: np.ndarray,
        y_val: np.ndarray,
        *,
        splits: Sequence[str] | np.ndarray,
        methods: Sequence[str] = ("isotonic", "sigmoid"),
    ) -> ProbabilityCalibrator:
        """Fit candidate calibrators on validation predictions and select lowest Brier/ECE."""
        validate_val_only_fit(splits, context="ProbabilityCalibrator.fit")
        p_raw = np.asarray(raw_probs_val, dtype=np.float64)
        y_arr = np.asarray(y_val, dtype=np.int64)
        if len(p_raw) != len(y_arr):
            raise ValueError("raw_probs_val and y_val must share identical length.")
        if len(np.unique(y_arr)) < 2:
            raise ValueError("Calibration requires both positive (1) and negative (0) samples in val.")
        if not np.isfinite(p_raw).all() or (p_raw < 0.0).any() or (p_raw > 1.0).any():
            raise ValueError("raw_probs_val must contain finite probabilities in [0, 1].")

        best_key: tuple[float, float] | None = None
        self.validation_metrics = {}

        for method in methods:
            if method == "isotonic":
                est: Any = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                est.fit(p_raw, y_arr)
                val_cal = np.clip(est.predict(p_raw), 0.0, 1.0)
            elif method == "sigmoid":
                est = LogisticRegression(solver="lbfgs", max_iter=1000)
                est.fit(_to_logit(p_raw), y_arr)
                val_cal = np.clip(est.predict_proba(_to_logit(p_raw))[:, 1], 0.0, 1.0)
            else:
                raise ValueError(f"Unsupported calibration method '{method}'.")

            brier = float(brier_score_loss(y_arr, val_cal))
            ece = expected_calibration_error(y_arr, val_cal)
            self.validation_metrics[method] = {"brier_score": brier, "ece": ece}

            rank = (brier, ece)
            if best_key is None or rank < best_key:
                best_key = rank
                self.best_method = method
                self._estimator = est

        if self._estimator is None or self.best_method is None:
            raise ValueError("No valid calibration method supplied.")

        cal_val = self.predict_proba(p_raw)
        self.decision_threshold, self.validation_f1_at_threshold = select_f1_threshold(
            cal_val, y_arr, splits=splits
        )
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        """Transform raw uncalibrated model probabilities into calibrated probabilities."""
        if self._estimator is None or self.best_method is None:
            raise RuntimeError("ProbabilityCalibrator must be fitted before predict_proba().")
        p_raw = np.asarray(raw_probs, dtype=np.float64)
        if self.best_method == "isotonic":
            assert isinstance(self._estimator, IsotonicRegression)
            return np.clip(self._estimator.predict(p_raw), 0.0, 1.0)
        assert isinstance(self._estimator, LogisticRegression)
        return np.clip(self._estimator.predict_proba(_to_logit(p_raw))[:, 1], 0.0, 1.0)


def calibrated_prob_to_risk_score(calibrated_probs: np.ndarray) -> np.ndarray:
    """Map calibrated probabilities `[0, 1]` cleanly to operational risk scores `[0.0, 100.0]`."""
    arr = np.asarray(calibrated_probs, dtype=np.float64)
    return np.clip(np.round(100.0 * arr, 2), 0.0, 100.0)


def map_risk_tier(
    risk_score: float,
    risk_tiers_cfg: dict[str, Any] | None = None,
) -> RiskTier:
    """Map numeric risk score `[0, 100]` to discrete RiskTier using config thresholds."""
    cfg = risk_tiers_cfg or DEFAULT_RISK_TIERS
    low_max = float(cfg.get("low_max", 35.0))
    med_max = float(cfg.get("medium_max", 65.0))
    high_max = float(cfg.get("high_max", 85.0))
    if risk_score < low_max:
        return RiskTier.LOW
    if risk_score < med_max:
        return RiskTier.MEDIUM
    if risk_score < high_max:
        return RiskTier.HIGH
    return RiskTier.CRITICAL


def anomaly_decision_to_score(
    decision_scores: np.ndarray,
    *,
    train_reference_scores: np.ndarray,
) -> np.ndarray:
    """Convert raw Isolation Forest `decision_function` values to `[0, 100]` anomaly scores.

    Higher values indicate stronger outlier deviation relative to the Train reference
    distribution. Explicitly NOT a calibrated probability (`is_probability=False`).
    """
    raw_anom = -np.asarray(decision_scores, dtype=np.float64)
    ref_anom = np.sort(-np.asarray(train_reference_scores, dtype=np.float64))
    if len(ref_anom) == 0:
        raise ValueError("train_reference_scores cannot be empty.")
    ranks = np.searchsorted(ref_anom, raw_anom, side="right") / float(len(ref_anom))
    return np.clip(np.round(100.0 * ranks, 2), 0.0, 100.0)
