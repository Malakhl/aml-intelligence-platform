"""FastAPI dependency providers for settings, adapters, SQLite repositories, and jobs."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

from fastapi import Depends, HTTPException, Request
from pydantic import SecretStr

from core.config import Settings
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from domain.adapters import AdapterRegistry, BaseDatasetAdapter
from domain.enums import DatasetId
from storage.repositories import (
    AuditLogRepository,
    DatasetRegistryRepository,
    InvestigationRepository,
    ScoreRepository,
)
from storage.sqlite_db import prepare_database


def default_feature_track(dataset_id: DatasetId) -> str:
    """Return canonical primary feature track per dataset."""
    return "paysim_pre_tx_causal" if dataset_id == DatasetId.PAYSIM else "elliptic_full_causal"


def get_app_settings(request: Request) -> Settings:
    """Return Settings attached to FastAPI application state."""
    return request.app.state.settings


def verify_optional_api_key(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> None:
    """Enforce `X-API-Key` header only when `API_AUTH_KEY` is configured in env."""
    if settings.api_auth_key is None:
        return
    expected = (
        settings.api_auth_key.get_secret_value()
        if isinstance(settings.api_auth_key, SecretStr)
        else str(settings.api_auth_key)
    )
    if not expected.strip():
        return
    provided = request.headers.get("X-API-Key")
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


def get_sqlite_db_path(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> Path:
    """Resolve the operational database; prepare it at most once per application instance."""
    db_path = settings.resolve_path(settings.sqlite_db_path)
    if getattr(request.app.state, "prepared_db_path", None) != db_path or not db_path.exists():
        prepare_database(db_path, auto_migrate=settings.db_auto_migrate)
        request.app.state.prepared_db_path = db_path
    return db_path


def get_score_repo(db_path: Path = Depends(get_sqlite_db_path)) -> ScoreRepository:
    return ScoreRepository(db_path)


def get_registry_repo(db_path: Path = Depends(get_sqlite_db_path)) -> DatasetRegistryRepository:
    return DatasetRegistryRepository(db_path)


def get_audit_repo(db_path: Path = Depends(get_sqlite_db_path)) -> AuditLogRepository:
    return AuditLogRepository(db_path)


def get_investigation_repo(db_path: Path = Depends(get_sqlite_db_path)) -> InvestigationRepository:
    return InvestigationRepository(db_path)


def build_adapter_registry(settings: Settings) -> AdapterRegistry:
    """Instantiate isolated PaySim and Elliptic adapters bound to settings directories."""
    raw_base = settings.resolve_path(settings.data_raw_dir)
    proc_base = settings.resolve_path(settings.data_processed_dir)
    art_base = settings.resolve_path(settings.data_artifacts_dir)
    db_path = settings.resolve_path(settings.sqlite_db_path)

    datasets_cfg = settings.load_yaml_config("datasets.yaml")
    registry = AdapterRegistry()
    registry.register(
        PaySimAdapter(
            settings=settings,
            datasets_cfg=datasets_cfg,
            paysim_dir=raw_base / "paysim",
            processed_dir=proc_base / "paysim",
            db_path=db_path,
            artifacts_dir=art_base,
        )
    )
    registry.register(
        EllipticAdapter(
            settings=settings,
            datasets_cfg=datasets_cfg,
            elliptic_dir=raw_base / "elliptic",
            processed_dir=proc_base / "elliptic",
            db_path=db_path,
            artifacts_dir=art_base,
        )
    )
    return registry


def get_dataset_adapter(
    dataset_id: DatasetId,
    settings: Settings = Depends(get_app_settings),
) -> BaseDatasetAdapter:
    """Resolve registered PaySim or Elliptic adapter by DatasetId."""
    registry = build_adapter_registry(settings)
    return registry.get(dataset_id)


def get_ingest_jobs_store(request: Request) -> dict[str, dict[str, Any]]:
    """Return in-memory job tracking dictionary on `app.state`."""
    return request.app.state.ingest_jobs
