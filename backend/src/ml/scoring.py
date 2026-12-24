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
from core.exceptions import (
    ConfigurationError,
    DataLeakageError,
    FeatureValidationError,
    ProvenanceMismatchError,
    ScoringResourceUnavailableError,
    TemporalConsistencyError,
)
from ml.provenance import verify_elliptic_identity, verify_paysim_provenance
from ml.split_resolution import (
    ResolvedRecordSplit,
    resolve_record_across_splits,
    resolve_record_split,
    resolve_split_record,
)
from domain.contracts import (
    CanonicalRiskAssessment,
    EllipticTxGraphPayload,
    GraphSubgraphPayload,
    PaySimAccountGraphPayload,
)
from domain.enums import DatasetId, GraphOntology
from ml.calibration import calibrated_prob_to_risk_score, map_risk_tier
from ml.trainer import load_trained_bundle
from xai.shap_engine import create_xgb_tree_explainer, explain_xgboost_batch

_VALID_SCORING_SPLITS: tuple[str, ...] = ("train", "val", "test")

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


def _validated_feature_frame(
    df: pd.DataFrame,
    feature_names: list[str],
    *,
    context: str,
) -> pd.DataFrame:
    """Select the model feature columns in trained order and reject invalid values."""
    missing = [name for name in feature_names if name not in df.columns]
    if missing:
        raise FeatureValidationError(
            f"Feature matrix for {context} is missing model feature(s): {missing[:5]}."
        )
    try:
        X = df[feature_names].astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise FeatureValidationError(f"Feature values for {context} are not numeric.") from exc
    # XGBoost handles NaN natively; infinities are always invalid.
    if np.isinf(X.to_numpy(dtype=np.float64)).any():
        raise FeatureValidationError(f"Feature matrix for {context} contains infinite values.")
    return X


def assert_temporal_consistency(
    dataset_id: DatasetId,
    subgraph: GraphSubgraphPayload,
    temporal_index: int,
    record_id: str | None = None,
    split: str | None = None,
) -> None:
    """Check that the assessment timestep matches the focal element of the causal subgraph.

    The assessment `temporal_index` is read from the model feature row. The subgraph
    focal edge (PaySim) or focal node (Elliptic) is read from the processed split
    file. Both must name the same timestep. A mismatch means the explained record
    and the graph context describe different points in time.
    """
    expected = int(temporal_index)
    if record_id is not None and str(subgraph.focal_record_id) != str(record_id):
        raise TemporalConsistencyError(
            f"Causal subgraph focal identity '{subgraph.focal_record_id}' does not match "
            f"assessment record_id '{record_id}' for dataset '{dataset_id.value}'."
        )

    if isinstance(subgraph, PaySimAccountGraphPayload):
        focal_edge = next((edge for edge in subgraph.edges if edge.is_focal_record), None)
        if focal_edge is None:
            raise TemporalConsistencyError(
                f"Causal subgraph for dataset '{dataset_id.value}' has no focal transfer edge."
            )
        if record_id is not None and str(focal_edge.record_id) != str(record_id):
            raise TemporalConsistencyError(
                f"Causal subgraph focal transfer edge '{focal_edge.record_id}' does not match "
                f"assessment record_id '{record_id}' for dataset '{dataset_id.value}'."
            )
        actual = int(focal_edge.step)
        focal_label = "focal transfer edge"
    elif isinstance(subgraph, EllipticTxGraphPayload):
        focal_node = next((node for node in subgraph.nodes if node.is_focal_record), None)
        if focal_node is None:
            raise TemporalConsistencyError(
                f"Causal subgraph for dataset '{dataset_id.value}' has no focal transaction node."
            )
        if record_id is not None and str(focal_node.tx_id) != str(record_id):
            raise TemporalConsistencyError(
                f"Causal subgraph focal transaction '{focal_node.tx_id}' does not match "
                f"assessment record_id '{record_id}' for dataset '{dataset_id.value}'."
            )
        actual = int(focal_node.time_step)
        focal_label = "focal transaction node"
    else:
        raise TemporalConsistencyError(
            f"Unsupported subgraph payload type for dataset '{dataset_id.value}'."
        )

    if actual != expected:
        raise TemporalConsistencyError(
            f"Assessment temporal_index ({expected}) does not match the causal subgraph "
            f"{focal_label} timestep ({actual}) for dataset '{dataset_id.value}'."
        )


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
    if split_name not in _VALID_SCORING_SPLITS:
        raise ConfigurationError(
            f"Unsupported scoring split '{split_name}'; expected one of {list(_VALID_SCORING_SPLITS)}."
        )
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
    # Provenance: the model's own feature track, and the Parquet track that holds those features.
    effective_track = str(metadata["feature_track"])
    src_track = (
        "paysim_pre_tx_causal"
        if (dataset_id == DatasetId.PAYSIM and effective_track == "paysim_tabular_only")
        else effective_track
    )
    feat_path = processed_dataset_dir / "features" / f"{src_track}_{split_name}.parquet"
    if not feat_path.is_file():
        raise ConfigurationError(f"Missing feature Parquet for scoring: {feat_path}")

    id_col = "record_id" if dataset_id == DatasetId.PAYSIM else "txId"
    time_col = "step" if dataset_id == DatasetId.PAYSIM else "time_step"

    try:
        pf = pq.ParquetFile(str(feat_path))
    except (OSError, ValueError) as exc:
        raise ScoringResourceUnavailableError("Feature Parquet could not be opened for scoring.") from exc
    for col in pf.schema_arrow.names:
        if col in _FORBIDDEN_SCORING_COLS:
            raise DataLeakageError(f"Forbidden ground-truth column '{col}' found in {feat_path}.")

    explainer = create_xgb_tree_explainer(model)
    read_cols = [id_col, time_col, *feature_names]

    for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
        df = batch.to_pandas()
        if df.empty:
            continue
        X_chunk = _validated_feature_frame(df, feature_names, context=f"{dataset_id.value}/{split_name}")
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
                "feature_track": effective_track,
                "feature_source_track": src_track,
                "split": split_name,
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
    effective_track = str(metadata["feature_track"])
    src_track = (
        "paysim_pre_tx_causal"
        if (dataset_id == DatasetId.PAYSIM and effective_track == "paysim_tabular_only")
        else effective_track
    )

    id_col = "record_id" if dataset_id == DatasetId.PAYSIM else "txId"
    time_col = "step" if dataset_id == DatasetId.PAYSIM else "time_step"
    features_dir = processed_dataset_dir / "features"

    focal_df: pd.DataFrame | None = None
    focal_split: str | None = None
    resolved_feature = resolve_record_split(
        dataset_id,
        str(record_id),
        processed_dataset_dir,
        source_track=src_track,
        file_kind="features",
        columns=[id_col, time_col, *feature_names, "source_row_index", "file_sha256"],
    )
    focal_split = resolved_feature.split
    focal_path = resolved_feature.path
    pf = pq.ParquetFile(str(focal_path))
    for col in pf.schema_arrow.names:
        if col in _FORBIDDEN_SCORING_COLS:
            raise DataLeakageError(f"Forbidden ground-truth column '{col}' found in {focal_path}.")
    keep_cols = [id_col, time_col, *feature_names]
    for col in ("source_row_index", "file_sha256"):
        if col in resolved_feature.frame.columns and col not in keep_cols:
            keep_cols.append(col)
    focal_df = resolved_feature.frame[keep_cols].copy()
    if focal_df.empty:
        raise KeyError(
            f"{dataset_id.value} record '{record_id}' not found under feature files '{src_track}_*.parquet'."
        )

    X_row = _validated_feature_frame(
        focal_df, feature_names, context=f"{dataset_id.value}/{focal_split}"
    )
    raw_prob = float(np.clip(model.predict_proba(X_row)[0, 1], 0.0, 1.0))
    cal_prob = float(calibrator.predict_proba(np.asarray([raw_prob], dtype=np.float64))[0])
    risk_score = float(calibrated_prob_to_risk_score(np.asarray([cal_prob]))[0])
    risk_tier = map_risk_tier(risk_score, models_cfg.get("risk_tiers"))

    shap_res = explain_xgboost_batch(model, X_row, dataset_id=dataset_id, top_k=top_k)
    t_idx = int(focal_df.iloc[0][time_col])

    if dataset_id == DatasetId.PAYSIM:
        split_resolved = resolve_record_split(
            dataset_id,
            str(record_id),
            processed_dataset_dir,
            file_kind="splits",
            columns=["record_id", "source_row_index", "file_sha256", "step"],
        )
        verify_paysim_provenance(
            record_id=str(record_id),
            feature_row=focal_df.iloc[0].to_dict(),
            split_row=split_resolved.row,
            processed_dir=processed_dataset_dir,
        )
    else:
        split_resolved = resolve_record_split(
            dataset_id,
            str(record_id),
            processed_dataset_dir,
            file_kind="splits",
            columns=["txId", "time_step"],
        )
        verify_elliptic_identity(
            str(record_id),
            t_idx,
            split_row=split_resolved.row,
        )

    subgraph = extract_subgraph_fn(str(record_id), hops, max_nodes)
    if dataset_id == DatasetId.PAYSIM:
        focal_edge = next((edge for edge in subgraph.edges if edge.is_focal_record), None)
        if focal_edge is not None:
            verify_paysim_provenance(
                record_id=str(record_id),
                feature_row=focal_df.iloc[0].to_dict(),
                focal_edge=focal_edge,
                processed_dir=processed_dataset_dir,
            )
    else:
        focal_node = next((node for node in subgraph.nodes if node.is_focal_record), None)
        if focal_node is not None:
            verify_elliptic_identity(
                str(record_id),
                t_idx,
                focal_node=focal_node,
            )

    assert_temporal_consistency(dataset_id, subgraph, t_idx, record_id=str(record_id))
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
        split=focal_split,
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
