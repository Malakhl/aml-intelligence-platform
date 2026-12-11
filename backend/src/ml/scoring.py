"""Zero-label batch scoring and single-record CanonicalRiskAssessment generation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError, DataLeakageError
from domain.contracts import CanonicalRiskAssessment, GraphSubgraphPayload
from domain.enums import DatasetId, GraphOntology
from ml.calibration import calibrated_prob_to_risk_score, map_risk_tier
from ml.trainer import load_trained_bundle
from xai.shap_engine import create_xgb_tree_explainer, explain_xgboost_batch

_FORBIDDEN_SCORING_COLS: tuple[str, ...] = (
    "isFraud",
    "isFlaggedFraud",
    "class",
    "raw_class",
    "proxy_ground_truth",
)


def _format_paysim_focus_label(
    splits_dir: Path,
    split_name: str,
    record_id: str,
    step: int,
) -> str:
    split_path = splits_dir / f"{split_name}.parquet"
    if split_path.is_file():
        hit = pq.read_table(
            str(split_path),
            columns=["type", "nameOrig", "nameDest"],
            filters=[("record_id", "==", record_id)],
        ).to_pandas()
        if not hit.empty:
            row = hit.iloc[0]
            return f"{row['type']} {row['nameOrig']} -> {row['nameDest']} @ step {step}"
    return f"PaySim {record_id} @ step {step}"


def _format_paysim_batch_focus_labels(
    splits_dir: Path,
    split_name: str,
    record_ids: list[str],
    steps: list[int],
) -> list[str]:
    split_path = splits_dir / f"{split_name}.parquet"
    lookup: dict[str, tuple[str, str, str]] = {}
    if split_path.is_file() and record_ids:
        meta_df = pq.read_table(
            str(split_path),
            columns=["record_id", "type", "nameOrig", "nameDest"],
            filters=[("record_id", "in", record_ids)],
        ).to_pandas()
        for rid, tx_t, orig, dest in zip(
            meta_df["record_id"].astype(str).tolist(),
            meta_df["type"].astype(str).tolist(),
            meta_df["nameOrig"].astype(str).tolist(),
            meta_df["nameDest"].astype(str).tolist(),
        ):
            lookup[rid] = (tx_t, orig, dest)

    labels: list[str] = []
    for rid, step_val in zip(record_ids, steps):
        info = lookup.get(rid)
        if info is not None:
            labels.append(f"{info[0]} {info[1]} -> {info[2]} @ step {step_val}")
        else:
            labels.append(f"PaySim {rid} @ step {step_val}")
    return labels


def iter_scored_records_for_split(
    dataset_id: DatasetId,
    feature_track: str,
    split_name: str,
    *,
    processed_dataset_dir: Path,
    artifacts_dir: Path | None = None,
    run_id: str | None = None,
    top_k: int = 10,
    batch_size: int = 10_000,
    settings: Settings | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream feature Parquet chunks and yield calibrated score + SHAP records for SQLite storage."""
    active = settings or get_settings()
    models_cfg = active.load_yaml_config("models.yaml")
    risk_tiers_cfg = models_cfg.get("risk_tiers")

    model, calibrator, metadata = load_trained_bundle(
        dataset_id,
        feature_track,
        artifacts_dir=artifacts_dir,
        run_id=run_id,
        settings=active,
    )
    feature_names = list(metadata["feature_names"])
    model_run_id = str(metadata["run_id"])
    src_track = (
        "paysim_pre_tx_causal"
        if (dataset_id == DatasetId.PAYSIM and feature_track == "paysim_tabular_only")
        else feature_track
    )
    feat_path = processed_dataset_dir / "features" / f"{src_track}_{split_name}.parquet"
    if not feat_path.is_file():
        raise ConfigurationError(f"Missing feature Parquet for scoring: {feat_path}")

    id_col = "record_id" if dataset_id == DatasetId.PAYSIM else "txId"
    time_col = "step" if dataset_id == DatasetId.PAYSIM else "time_step"

    pf = pq.ParquetFile(str(feat_path))
    for col in pf.schema_arrow.names:
        if col in _FORBIDDEN_SCORING_COLS:
            raise DataLeakageError(f"Forbidden ground-truth column '{col}' found in {feat_path}.")

    explainer = create_xgb_tree_explainer(model)
    read_cols = [id_col, time_col, *feature_names]

    for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
        df = batch.to_pandas()
        if df.empty:
            continue
        X_chunk = df[feature_names].astype(np.float64)
        raw_probs = np.clip(np.asarray(model.predict_proba(X_chunk)[:, 1], dtype=np.float64), 0.0, 1.0)
        cal_probs = calibrator.predict_proba(raw_probs)
        risk_scores = calibrated_prob_to_risk_score(cal_probs)

        shap_res = explain_xgboost_batch(
            model,
            X_chunk,
            dataset_id=dataset_id,
            top_k=top_k,
            explainer=explainer,
        )

        record_ids = df[id_col].astype(str).tolist()
        t_indices = [int(v) for v in df[time_col].tolist()]
        if dataset_id == DatasetId.PAYSIM:
            focus_labels = _format_paysim_batch_focus_labels(
                processed_dataset_dir / "splits",
                split_name,
                record_ids,
                t_indices,
            )
        else:
            focus_labels = [
                f"Bitcoin Tx {rid} @ time_step {t_idx}" for rid, t_idx in zip(record_ids, t_indices)
            ]

        for idx in range(len(record_ids)):
            r_score = float(risk_scores[idx])
            r_tier = map_risk_tier(r_score, risk_tiers_cfg)
            attrs_dicts = [a.model_dump(mode="json") for a in shap_res.per_record_attributions[idx]]
            yield {
                "dataset_id": dataset_id.value,
                "record_id": record_ids[idx],
                "split": split_name,
                "temporal_index": t_indices[idx],
                "entity_focus_label": focus_labels[idx],
                "model_run_id": model_run_id,
                "feature_track": feature_track,
                "raw_probability": round(float(raw_probs[idx]), 6),
                "calibrated_probability": round(float(cal_probs[idx]), 6),
                "risk_score": r_score,
                "risk_tier": r_tier.value,
                "graph_contrib_ratio": shap_res.per_record_graph_ratios[idx],
                "shap_summary_json": json.dumps(attrs_dicts),
            }


def score_single_record_to_assessment(
    dataset_id: DatasetId,
    record_id: str,
    feature_track: str,
    *,
    processed_dataset_dir: Path,
    extract_subgraph_fn: Callable[[str, int, int], GraphSubgraphPayload],
    artifacts_dir: Path | None = None,
    run_id: str | None = None,
    hops: int = 2,
    max_nodes: int = 120,
    top_k: int = 10,
    settings: Settings | None = None,
) -> CanonicalRiskAssessment:
    """Compute calibrated score, verified SHAP explanation, and subgraph -> CanonicalRiskAssessment."""
    active = settings or get_settings()
    datasets_cfg = active.load_yaml_config("datasets.yaml")
    models_cfg = active.load_yaml_config("models.yaml")

    model, calibrator, metadata = load_trained_bundle(
        dataset_id,
        feature_track,
        artifacts_dir=artifacts_dir,
        run_id=run_id,
        settings=active,
    )
    feature_names = list(metadata["feature_names"])
    model_run_id = str(metadata["run_id"])
    src_track = (
        "paysim_pre_tx_causal"
        if (dataset_id == DatasetId.PAYSIM and feature_track == "paysim_tabular_only")
        else feature_track
    )

    id_col = "record_id" if dataset_id == DatasetId.PAYSIM else "txId"
    time_col = "step" if dataset_id == DatasetId.PAYSIM else "time_step"
    features_dir = processed_dataset_dir / "features"

    focal_df: pd.DataFrame | None = None
    focal_split: str | None = None
    for split_name in ("test", "val", "train"):
        fpath = features_dir / f"{src_track}_{split_name}.parquet"
        if not fpath.is_file():
            continue
        pf = pq.ParquetFile(str(fpath))
        for col in pf.schema_arrow.names:
            if col in _FORBIDDEN_SCORING_COLS:
                raise DataLeakageError(f"Forbidden ground-truth column '{col}' found in {fpath}.")
        hit = pq.read_table(
            str(fpath),
            columns=[id_col, time_col, *feature_names],
            filters=[(id_col, "==", str(record_id))],
        ).to_pandas()
        if not hit.empty:
            focal_df = hit.iloc[[0]]
            focal_split = split_name
            break

    if focal_df is None or focal_split is None:
        raise KeyError(
            f"{dataset_id.value} record '{record_id}' not found under feature files '{src_track}_*.parquet'."
        )

    X_row = focal_df[feature_names].astype(np.float64)
    raw_prob = float(np.clip(model.predict_proba(X_row)[0, 1], 0.0, 1.0))
    cal_prob = float(calibrator.predict_proba(np.asarray([raw_prob], dtype=np.float64))[0])
    risk_score = float(calibrated_prob_to_risk_score(np.asarray([cal_prob]))[0])
    risk_tier = map_risk_tier(risk_score, models_cfg.get("risk_tiers"))

    shap_res = explain_xgboost_batch(model, X_row, dataset_id=dataset_id, top_k=top_k)
    t_idx = int(focal_df.iloc[0][time_col])

    subgraph = extract_subgraph_fn(str(record_id), hops, max_nodes)
    ontology = (
        GraphOntology.ACCOUNT_TRANSFER_NETWORK
        if dataset_id == DatasetId.PAYSIM
        else GraphOntology.TRANSACTION_DEPENDENCY_GRAPH
    )
    focus_label = (
        _format_paysim_focus_label(processed_dataset_dir / "splits", focal_split, str(record_id), t_idx)
        if dataset_id == DatasetId.PAYSIM
        else f"Bitcoin Tx {record_id} @ time_step {t_idx}"
    )
    disclaimer = str(datasets_cfg[dataset_id.value]["label_semantics_disclaimer"]).strip()

    return CanonicalRiskAssessment(
        dataset_id=dataset_id,
        record_id=str(record_id),
        entity_focus_label=focus_label,
        graph_ontology=ontology,
        temporal_index=t_idx,
        model_run_id=model_run_id,
        raw_probability=round(raw_prob, 6),
        calibrated_probability=round(cal_prob, 6),
        risk_score=risk_score,
        risk_tier=risk_tier,
        label_semantics_disclaimer=disclaimer,
        shap_base_value=round(shap_res.base_value, 6),
        top_attributions=shap_res.per_record_attributions[0],
        graph_contribution_ratio=shap_res.per_record_graph_ratios[0],
        subgraph=subgraph,
    )
