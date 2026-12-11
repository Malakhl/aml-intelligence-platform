"""Separate Rule Baseline (`isFlaggedFraud`), Linear/RF Baselines, and Isolation Forest Anomaly Detector."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.exceptions import DataLeakageError
from ml.calibration import anomaly_decision_to_score
from ml.evaluation import evaluate_binary_predictions


def assert_train_only_fit(
    splits: Sequence[str] | np.ndarray | None,
    *,
    context: str,
) -> None:
    """Enforce that supervised models and anomaly detectors never train on `val` or `test` rows."""
    if splits is None:
        return
    split_vals = {str(s) for s in splits}
    non_train = split_vals - {"train"}
    if non_train:
        raise DataLeakageError(
            f"{context} must fit strictly on 'train' split only; received forbidden split(s): {sorted(non_train)}."
        )


def evaluate_paysim_rule_baseline(
    labels_df: pd.DataFrame,
    *,
    split: str | None = None,
) -> dict[str, Any]:
    """Evaluate PaySim `isFlaggedFraud` rule baseline strictly from isolated `labels_metadata`.

    `isFlaggedFraud` never enters ML feature matrices `X`.
    """
    work = labels_df if split is None else labels_df.loc[labels_df["split"] == split]
    if work.empty:
        return evaluate_binary_predictions(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            threshold=0.5,
            is_probability=False,
        )
    y_true = work["isFraud"].to_numpy(dtype=np.int64)
    y_flag = work["isFlaggedFraud"].to_numpy(dtype=np.float64)
    metrics = evaluate_binary_predictions(
        y_true,
        y_flag,
        threshold=0.5,
        is_probability=False,
    )
    metrics["model_family"] = "rule_isFlaggedFraud"
    metrics["split"] = split or "all"
    return metrics


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    splits: Sequence[str] | np.ndarray | None = None,
    max_iter: int = 1000,
    solver: str = "lbfgs",
    random_state: int = 42,
) -> Pipeline:
    """Train balanced Logistic Regression baseline (`StandardScaler` + `LogisticRegression`)."""
    assert_train_only_fit(splits, context="train_logistic_regression")
    if len(np.unique(y_train)) < 2:
        raise ValueError("Logistic Regression training requires both positive and negative classes in train.")
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=max_iter,
                    solver=solver,
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    splits: Sequence[str] | np.ndarray | None = None,
    n_estimators: int = 200,
    max_depth: int = 12,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train balanced Random Forest baseline strictly on Train split."""
    assert_train_only_fit(splits, context="train_random_forest")
    if len(np.unique(y_train)) < 2:
        raise ValueError("Random Forest training requires both positive and negative classes in train.")
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def train_isolation_forest(
    X_train: np.ndarray,
    *,
    splits: Sequence[str] | np.ndarray | None = None,
    n_estimators: int = 200,
    random_state: int = 42,
) -> tuple[IsolationForest, np.ndarray]:
    """Train unsupervised Isolation Forest strictly on Train features without labels.

    Returns `(model, train_decision_reference)` for non-probabilistic anomaly scoring.
    """
    assert_train_only_fit(splits, context="train_isolation_forest")
    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_train)
    train_decision = iso.decision_function(X_train)
    return iso, train_decision


def score_isolation_forest(
    model: IsolationForest,
    train_decision_reference: np.ndarray,
    X: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute raw and `[0, 100]` ranked anomaly scores (explicitly NOT probabilities)."""
    decision = model.decision_function(X)
    anomaly_0_100 = anomaly_decision_to_score(
        decision,
        train_reference_scores=train_decision_reference,
    )
    return {
        "raw_anomaly_score": -decision,
        "anomaly_score": anomaly_0_100,
    }
