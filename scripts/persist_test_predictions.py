"""Persist out-of-sample test predictions for every trained bundle (strictly read-only on models).

Writes `data/artifacts/evaluation/predictions/<dataset>/<run_id>.csv` with
`y_true, y_prob, y_pred, time_step` so that bootstrap confidence intervals and per-step audits can be
recomputed without re-scoring or retraining. Existing model bundles, raw/processed datasets, Neo4j
data and SQLite/MLflow databases are never modified.

Each recomputed metric is compared against the persisted `metadata.json` test metrics before the file
is written; a mismatch aborts the run instead of persisting unverifiable scores.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ml.calibration import anomaly_decision_to_score
from ml.evaluation import evaluate_binary_predictions


def _iter_bundles(models_root: Path) -> list[tuple[str, Path, dict[str, Any]]]:
    found: list[tuple[str, Path, dict[str, Any]]] = []
    for meta_path in sorted(models_root.glob("*/*/metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        found.append((str(meta["dataset_id"]), meta_path.parent, meta))
    return found


def _paysim_frame(processed_dir: Path, track: str) -> pd.DataFrame:
    src_track = "paysim_pre_tx_causal" if track in {"paysim_tabular_only", "rule_isFlaggedFraud_only"} else track
    return pd.read_parquet(processed_dir / "paysim" / "features" / f"{src_track}_test.parquet")


def _elliptic_frame(processed_dir: Path, track: str) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / "elliptic" / "features" / f"{track}_test.parquet")


def _score_paysim(
    bundle_dir: Path,
    meta: dict[str, Any],
    processed_dir: Path,
) -> pd.DataFrame:
    track = str(meta["feature_track"])
    df = _paysim_frame(processed_dir, track)
    labels = pd.read_parquet(processed_dir / "paysim" / "labels_metadata.parquet", columns=["record_id", "isFraud", "isFlaggedFraud"])
    y_map = dict(zip(labels["record_id"].astype(str), labels["isFraud"].astype(int)))
    flag_map = dict(zip(labels["record_id"].astype(str), labels["isFlaggedFraud"].astype(float)))

    rids = df["record_id"].astype(str).to_numpy()
    y_true = np.asarray([y_map[r] for r in rids], dtype=np.int64)
    threshold = float((meta.get("test_metrics") or {}).get("threshold") or 0.5)
    family = str(meta["model_family"])

    if family == "rule_baseline":
        y_prob = np.asarray([flag_map[r] for r in rids], dtype=np.float64)
        is_probability = False
    else:
        model = joblib.load(bundle_dir / "model.joblib")
        feature_names = list(meta["feature_names"])
        X = df[feature_names].astype(np.float64).to_numpy()
        if family == "isolation_forest":
            payload = model if isinstance(model, dict) else {"model": model, "train_decision_reference": None}
            raw = payload["model"].decision_function(X)
            y_prob = anomaly_decision_to_score(raw, train_reference_scores=payload["train_decision_reference"])
            is_probability = False
        else:
            raw = np.clip(np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64), 0.0, 1.0)
            calibrator = joblib.load(bundle_dir / "calibrator.joblib")
            y_prob = np.clip(np.asarray(calibrator.predict_proba(raw), dtype=np.float64), 0.0, 1.0)
            is_probability = True

    return pd.DataFrame(
        {
            "dataset_id": "paysim",
            "run_id": str(meta["run_id"]),
            "feature_track": track,
            "model_family": family,
            "split": "test",
            "record_id": rids,
            "time_step": df["step"].to_numpy(dtype=np.int64),
            "y_true": y_true,
            "y_prob": y_prob,
            "y_pred": (y_prob >= threshold).astype(np.int64),
            "threshold": threshold,
            "is_probability": is_probability,
        }
    )


def _score_elliptic(
    bundle_dir: Path,
    meta: dict[str, Any],
    processed_dir: Path,
) -> pd.DataFrame:
    track = str(meta["feature_track"])
    df = _elliptic_frame(processed_dir, track)
    labels = pd.read_parquet(processed_dir / "elliptic" / "labels_metadata.parquet", columns=["txId", "proxy_ground_truth"])
    truth = dict(zip(labels["txId"].astype(str), labels["proxy_ground_truth"].astype(str)))

    truths = [truth[str(tid)] for tid in df["txId"].astype(str)]
    labeled_mask = np.asarray([t in {"illicit", "licit"} for t in truths], dtype=bool)
    work = df.loc[labeled_mask].reset_index(drop=True)

    model = joblib.load(bundle_dir / "model.joblib")
    feature_names = list(meta["feature_names"])
    X = work[feature_names].astype(np.float64).to_numpy()
    raw = np.clip(np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64), 0.0, 1.0)
    calibrator = joblib.load(bundle_dir / "calibrator.joblib")
    y_prob = np.clip(np.asarray(calibrator.predict_proba(raw), dtype=np.float64), 0.0, 1.0)

    y_true = np.asarray(
        [1 if truth[str(tid)] == "illicit" else 0 for tid in work["txId"].astype(str)],
        dtype=np.int64,
    )
    threshold = float((meta.get("test_metrics") or {}).get("threshold") or 0.5)
    return pd.DataFrame(
        {
            "dataset_id": "elliptic",
            "run_id": str(meta["run_id"]),
            "feature_track": track,
            "model_family": str(meta["model_family"]),
            "split": "test",
            "record_id": work["txId"].astype(str).to_numpy(),
            "time_step": work["time_step"].to_numpy(dtype=np.int64),
            "y_true": y_true,
            "y_prob": y_prob,
            "y_pred": (y_prob >= threshold).astype(np.int64),
            "threshold": threshold,
            "is_probability": True,
        }
    )


def _assert_matches_metadata(frame: pd.DataFrame, meta: dict[str, Any]) -> None:
    """Refuse to persist predictions that do not reproduce the persisted test metrics."""
    persisted = meta.get("test_metrics") or {}
    if int(persisted.get("n_samples") or -1) != len(frame):
        raise SystemExit(
            f"{meta['run_id']}: recomputed n_samples={len(frame)} != persisted {persisted.get('n_samples')}."
        )
    if int(persisted.get("pos_count") or -1) != int(frame["y_true"].sum()):
        raise SystemExit(
            f"{meta['run_id']}: recomputed pos_count={int(frame['y_true'].sum())} != persisted "
            f"{persisted.get('pos_count')}."
        )
    metrics = evaluate_binary_predictions(
        frame["y_true"].to_numpy(dtype=np.int64),
        frame["y_prob"].to_numpy(dtype=np.float64),
        threshold=float(frame["threshold"].iloc[0]),
        is_probability=bool(frame["is_probability"].iloc[0]),
    )
    for key in ("pr_auc", "f1_at_threshold", "roc_auc"):
        expected = persisted.get(key)
        observed = metrics.get(key)
        if expected is None or observed is None:
            continue
        if abs(float(expected) - float(observed)) > 1e-6:
            raise SystemExit(
                f"{meta['run_id']}: recomputed {key}={observed:.9f} != persisted {float(expected):.9f}."
            )


def main() -> int:
    artifacts_dir = PROJECT_ROOT / "data" / "artifacts"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    out_root = artifacts_dir / "evaluation" / "predictions"
    out_root.mkdir(parents=True, exist_ok=True)

    index: list[dict[str, Any]] = []
    for dataset_id, bundle_dir, meta in _iter_bundles(artifacts_dir / "models"):
        if dataset_id == "paysim":
            frame = _score_paysim(bundle_dir, meta, processed_dir)
        elif dataset_id == "elliptic":
            frame = _score_elliptic(bundle_dir, meta, processed_dir)
        else:
            continue
        _assert_matches_metadata(frame, meta)

        ds_out = out_root / dataset_id
        ds_out.mkdir(parents=True, exist_ok=True)
        out_path = ds_out / f"{meta['run_id']}.csv"
        frame.to_csv(out_path, index=False)
        index.append(
            {
                "dataset_id": dataset_id,
                "run_id": str(meta["run_id"]),
                "feature_track": str(meta["feature_track"]),
                "model_family": str(meta["model_family"]),
                "n_samples": int(len(frame)),
                "pos_count": int(frame["y_true"].sum()),
                "pr_auc": round(float(average_precision_score(frame["y_true"], frame["y_prob"])), 6),
                "path": out_path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )
        print(f"[prediction] {out_path.relative_to(PROJECT_ROOT).as_posix()} n={len(frame)} pos={int(frame['y_true'].sum())}")

    (out_root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(json.dumps({"persisted": len(index), "output_dir": out_root.relative_to(PROJECT_ROOT).as_posix()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
