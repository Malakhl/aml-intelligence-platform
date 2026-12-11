"""Dataset metadata and background ingestion endpoints (`/api/v1/datasets`)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from api.dependencies import (
    build_adapter_registry,
    get_app_settings,
    get_ingest_jobs_store,
    get_registry_repo,
    get_score_repo,
    verify_optional_api_key,
)
from api.schemas import DatasetMetadataResponse, IngestRequest, JobStatusResponse
from core.config import Settings
from datasets.paysim_adapter import PaySimAdapter
from domain.enums import DatasetId, GraphOntology
from storage.repositories import DatasetRegistryRepository, ScoreRepository, utc_now_iso

router = APIRouter(
    prefix="/datasets",
    tags=["datasets"],
    dependencies=[Depends(verify_optional_api_key)],
)


def _run_ingest_job(
    job_id: str,
    dataset_id: DatasetId,
    req: IngestRequest,
    settings: Settings,
    jobs_store: dict[str, dict[str, Any]],
) -> None:
    jobs_store[job_id]["status"] = "running"
    jobs_store[job_id]["updated_at"] = utc_now_iso()
    try:
        registry = build_adapter_registry(settings)
        adapter = registry.get(dataset_id)
        if isinstance(adapter, PaySimAdapter) and req.paysim_filename is not None:
            adapter.filename = req.paysim_filename

        validation_summary = adapter.validate_raw_files()
        if req.dry_run:
            result: dict[str, Any] = {"dry_run": True, "validation": validation_summary}
        else:
            split_summary = adapter.build_temporal_splits()
            result = {
                "dry_run": False,
                "validation": validation_summary,
                "splits": split_summary,
                "neo4j_loaded": False,
            }
            if not req.skip_neo4j:
                from graph.neo4j_client import Neo4jClient
                from graph.neo4j_schema import load_elliptic_graph, load_paysim_graph

                with Neo4jClient(settings) as neo:
                    if dataset_id == DatasetId.PAYSIM:
                        result["neo4j"] = load_paysim_graph(
                            neo,
                            adapter.processed_dir,  # type: ignore[attr-defined]
                            profile=req.profile or settings.ingest_paysim_profile,
                            batch_size=settings.neo4j_batch_size,
                        )
                    else:
                        result["neo4j"] = load_elliptic_graph(
                            neo,
                            adapter.processed_dir,  # type: ignore[attr-defined]
                            batch_size=settings.neo4j_batch_size,
                        )
                    result["neo4j_loaded"] = True

        jobs_store[job_id]["status"] = "completed"
        jobs_store[job_id]["result"] = result
        jobs_store[job_id]["updated_at"] = utc_now_iso()
    except Exception as exc:
        jobs_store[job_id]["status"] = "failed"
        jobs_store[job_id]["error"] = str(exc)
        jobs_store[job_id]["updated_at"] = utc_now_iso()


@router.get("", response_model=list[DatasetMetadataResponse], summary="List datasets and split caveats")
def list_datasets(
    settings: Settings = Depends(get_app_settings),
    registry_repo: DatasetRegistryRepository = Depends(get_registry_repo),
    score_repo: ScoreRepository = Depends(get_score_repo),
) -> list[DatasetMetadataResponse]:
    cfg = settings.load_yaml_config("datasets.yaml")
    reg_by_id = {row["dataset_id"]: row for row in registry_repo.list_datasets()}

    items: list[DatasetMetadataResponse] = []
    for ds_id in (DatasetId.PAYSIM, DatasetId.ELLIPTIC):
        ds_cfg = cfg[ds_id.value]
        splits = ds_cfg["splits"]
        reg = reg_by_id.get(ds_id.value)
        tier_counts = score_repo.count_by_risk_tier(ds_id)
        items.append(
            DatasetMetadataResponse(
                dataset_id=ds_id,
                graph_ontology=GraphOntology(ds_cfg["graph_ontology"]),
                prediction_unit=str(ds_cfg["prediction_unit"]),
                operational_mode=str(ds_cfg["operational_mode"]),
                train_cutoff=int(splits["train_end_step"]),
                val_cutoff=int(splits["val_end_step"]),
                test_start_step=int(splits["test_start_step"]),
                label_semantics_disclaimer=str(ds_cfg["label_semantics_disclaimer"]).strip(),
                ingested=reg is not None,
                raw_record_count=int(reg["raw_record_count"]) if reg else None,
                file_sha256=str(reg["file_sha256"]) if reg else None,
                ingested_at=str(reg["ingested_at"]) if reg else None,
                scored_counts_by_tier=tier_counts,
            )
        )
    return items


@router.post(
    "/{dataset_id}/ingest",
    response_model=JobStatusResponse,
    status_code=202,
    summary="Trigger background validation and dataset ingestion",
)
def trigger_ingest(
    dataset_id: DatasetId,
    req: IngestRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_app_settings),
    jobs_store: dict[str, dict[str, Any]] = Depends(get_ingest_jobs_store),
) -> JobStatusResponse:
    job_id = f"job_{dataset_id.value}_{uuid.uuid4().hex[:10]}"
    now = utc_now_iso()
    record: dict[str, Any] = {
        "job_id": job_id,
        "dataset_id": dataset_id,
        "status": "queued",
        "dry_run": req.dry_run,
        "created_at": now,
        "updated_at": now,
        "result": None,
        "error": None,
    }
    jobs_store[job_id] = record
    background_tasks.add_task(_run_ingest_job, job_id, dataset_id, req, settings, jobs_store)
    return JobStatusResponse.model_validate(record)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, summary="Poll background ingestion job status")
def get_ingest_job(
    job_id: str,
    jobs_store: dict[str, dict[str, Any]] = Depends(get_ingest_jobs_store),
) -> JobStatusResponse:
    job = jobs_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found.")
    return JobStatusResponse.model_validate(job)
