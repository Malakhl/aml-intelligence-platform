"""Health & dependency readiness endpoint (`GET /api/v1/health`)."""

from __future__ import annotations

from pathlib import Path

import mlflow
from fastapi import APIRouter, Depends

from api.dependencies import get_app_settings, get_sqlite_db_path
from api.schemas import DependencyStatus, HealthResponse
from core.config import Settings
from core.exceptions import ConfigurationError
from graph.neo4j_client import Neo4jClient, Neo4jConnectionError
from ml.trainer import resolve_mlflow_tracking_uri
from storage.sqlite_db import connect_sqlite

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness and dependency readiness")
def get_health(
    settings: Settings = Depends(get_app_settings),
    db_path: Path = Depends(get_sqlite_db_path),
) -> HealthResponse:
    deps: dict[str, DependencyStatus] = {}

    # 1. SQLite WAL check
    sqlite_ok = False
    try:
        conn = connect_sqlite(db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            sqlite_ok = True
            deps["sqlite"] = DependencyStatus(status="healthy", extra={"journal_mode": str(mode)})
        finally:
            conn.close()
    except Exception as exc:
        deps["sqlite"] = DependencyStatus(status="unhealthy", detail=str(exc))

    # 2. MLflow tracking check
    try:
        uri = resolve_mlflow_tracking_uri(settings)
        client = mlflow.tracking.MlflowClient(tracking_uri=uri)
        exps = client.search_experiments()
        deps["mlflow"] = DependencyStatus(
            status="healthy",
            extra={"tracking_uri": uri, "experiment_count": len(exps)},
        )
    except Exception as exc:
        deps["mlflow"] = DependencyStatus(status="unavailable", detail=str(exc))

    # 3. Neo4j Bolt connectivity check (short 1.5s timeout; graceful when unconfigured/offline)
    try:
        settings.require_neo4j_credentials()
        with Neo4jClient(settings, connection_timeout=1.5) as neo:
            info = neo.verify_connectivity()
        deps["neo4j"] = DependencyStatus(status=str(info.get("status", "healthy")), extra=info)
    except ConfigurationError as exc:
        deps["neo4j"] = DependencyStatus(status="unconfigured", detail=str(exc))
    except (Neo4jConnectionError, OSError, Exception) as exc:
        deps["neo4j"] = DependencyStatus(status="unavailable", detail=str(exc))

    return HealthResponse(
        status="ok" if sqlite_ok else "degraded",
        app_env=settings.app_env,
        llm_provider=settings.llm_provider.value,
        dependencies=deps,
    )
