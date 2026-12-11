"""Model observatory and evaluation artifact endpoints (`/api/v1/models`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from api.dependencies import get_app_settings, verify_optional_api_key
from api.schemas import ModelEvaluationDetail, ModelRunSummary
from core.config import Settings
from domain.enums import DatasetId

router = APIRouter(
    prefix="/models",
    tags=["models"],
    dependencies=[Depends(verify_optional_api_key)],
)

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def _load_bundle_metadatas(settings: Settings) -> list[tuple[Path, dict[str, Any]]]:
    models_root = settings.resolve_path(settings.data_artifacts_dir) / "models"
    if not models_root.is_dir():
        return []
    items: list[tuple[Path, dict[str, Any]]] = []
    for meta_path in models_root.glob("*/*/metadata.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            items.append((meta_path.parent, meta))
        except Exception:
            continue
    items.sort(key=lambda pair: str(pair[1].get("created_at") or ""), reverse=True)
    return items


@router.get("", response_model=list[ModelRunSummary], summary="List trained models and baselines")
def list_models(
    dataset_id: DatasetId | None = Query(default=None),
    feature_track: str | None = Query(default=None),
    settings: Settings = Depends(get_app_settings),
) -> list[ModelRunSummary]:
    bundles = _load_bundle_metadatas(settings)
    results: list[ModelRunSummary] = []
    for _bdir, meta in bundles:
        ds = str(meta.get("dataset_id") or "")
        ft = str(meta.get("feature_track") or "")
        if dataset_id is not None and ds != dataset_id.value:
            continue
        if feature_track is not None and ft != feature_track:
            continue
        val_m = meta.get("val_metrics") or {}
        test_m = meta.get("test_metrics") or {}
        global_shap = meta.get("global_shap") or {}
        results.append(
            ModelRunSummary(
                run_id=str(meta["run_id"]),
                mlflow_run_id=meta.get("mlflow_run_id"),
                dataset_id=DatasetId(ds),
                feature_track=ft,
                model_family=str(meta.get("model_family") or "unknown"),
                val_pr_auc=val_m.get("pr_auc"),
                test_pr_auc=test_m.get("pr_auc"),
                test_roc_auc=test_m.get("roc_auc"),
                test_brier_score=test_m.get("brier_score"),
                shap_max_additivity_error=global_shap.get("max_additivity_error") if isinstance(global_shap, dict) else None,
                unknown_excluded_counts=dict(meta.get("unknown_excluded_counts") or {}),
                created_at=meta.get("created_at"),
            )
        )
    return results


@router.get("/{run_id}/evaluation", response_model=ModelEvaluationDetail, summary="Fetch model evaluation metrics and SHAP")
def get_model_evaluation(
    run_id: str,
    settings: Settings = Depends(get_app_settings),
) -> ModelEvaluationDetail:
    if not _SAFE_RUN_ID_RE.match(run_id):
        raise HTTPException(status_code=422, detail="Invalid run_id format.")

    bundles = _load_bundle_metadatas(settings)
    matched: tuple[Path, dict[str, Any]] | None = next(
        ((bdir, meta) for bdir, meta in bundles if meta.get("run_id") == run_id or meta.get("mlflow_run_id") == run_id),
        None,
    )
    if matched is None:
        raise HTTPException(status_code=404, detail=f"Model run '{run_id}' not found.")

    bundle_dir, meta = matched
    drift_rows: list[dict[str, Any]] = []
    drift_path = bundle_dir / "per_step_drift.csv"
    if drift_path.is_file():
        df = pd.read_csv(drift_path)
        drift_rows = json.loads(df.to_json(orient="records"))

    global_shap = meta.get("global_shap")
    if global_shap is None and (bundle_dir / "global_shap.json").is_file():
        global_shap = json.loads((bundle_dir / "global_shap.json").read_text(encoding="utf-8"))

    return ModelEvaluationDetail(
        run_id=str(meta["run_id"]),
        mlflow_run_id=meta.get("mlflow_run_id"),
        dataset_id=DatasetId(str(meta["dataset_id"])),
        feature_track=str(meta["feature_track"]),
        model_family=str(meta["model_family"]),
        params=dict(meta.get("params") or {}),
        feature_names=list(meta.get("feature_names") or []),
        val_metrics=dict(meta.get("val_metrics") or {}),
        test_metrics=dict(meta.get("test_metrics") or {}),
        per_step_drift=drift_rows,
        global_shap=global_shap,
        unknown_excluded_counts=dict(meta.get("unknown_excluded_counts") or {}),
    )
