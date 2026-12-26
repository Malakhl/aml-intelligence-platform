"""FastAPI application factory, lifespan hooks, X-Request-ID tracing, CORS, and RFC 7807 errors."""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.routers import (
    alerts,
    analyze,
    datasets,
    evaluation,
    graph,
    health,
    investigations,
    models,
    reports,
)
from api.schemas import ProblemDetail
from core.config import Settings, get_settings
from core.exceptions import (
    AMLPlatformError,
    ConfigurationError,
    DataLeakageError,
    DatasetIntegrityError,
    FeatureValidationError,
    GroundTruthIsolationError,
    ModelBundleNotFoundError,
    ModelBundleValidationError,
    OntologyIsolationError,
    ProviderConfigError,
    ProvenanceMismatchError,
    ScoringResourceUnavailableError,
    ShapAdditivityError,
    TemporalConsistencyError,
)
from core.logging import configure_logging, get_logger
from storage.sqlite_db import prepare_database

logger = get_logger(__name__)
_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

_HTTP_STATUS_TITLES: dict[int, str] = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    422: "Unprocessable Entity",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


def _problem_response(
    request: Request,
    *,
    status_code: int,
    title: str,
    detail: str,
    problem_type: str | None = None,
) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    payload = ProblemDetail(
        type=problem_type or f"https://aml-platform.local/errors/{status_code}",
        title=title,
        status=status_code,
        detail=detail,
        request_id=req_id,
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        media_type="application/problem+json",
        headers={"X-Request-ID": req_id},
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct configured FastAPI application mounted under `/api/v1`."""
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        db_path = app_instance.state.settings.resolve_path(app_instance.state.settings.sqlite_db_path)
        prepare_database(db_path, auto_migrate=app_instance.state.settings.db_auto_migrate)
        app_instance.state.prepared_db_path = db_path
        yield

    application = FastAPI(
        title="AML Detection & Multi-Agent Investigation Platform API",
        version="0.1.0",
        description=(
            "Dual-ontology (PaySim account-transfer & Elliptic Bitcoin tx-dependency) AML detection, "
            "TreeSHAP explainability, 4-agent grounded investigation, and SAR export API."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    application.state.settings = active_settings
    application.state.ingest_jobs = {}

    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Content-Disposition"],
    )

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next: Any):
        incoming = request.headers.get("X-Request-ID")
        req_id = incoming if (incoming and _SAFE_REQ_ID_RE.match(incoming)) else uuid.uuid4().hex
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @application.exception_handler(StarletteHTTPException)
    async def handle_http_exc(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _problem_response(
            request,
            status_code=exc.status_code,
            title=_HTTP_STATUS_TITLES.get(exc.status_code, "HTTP Error"),
            detail=str(exc.detail),
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation_exc(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=422,
            title="Validation Error",
            detail=str(exc.errors()),
            problem_type="https://aml-platform.local/errors/validation",
        )

    @application.exception_handler(ConfigurationError)
    async def handle_config_exc(request: Request, exc: ConfigurationError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=400,
            title="Configuration Error",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/configuration",
        )

    @application.exception_handler(DatasetIntegrityError)
    async def handle_integrity_exc(request: Request, exc: DatasetIntegrityError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=422,
            title="Dataset Integrity Error",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/dataset-integrity",
        )

    @application.exception_handler(OntologyIsolationError)
    async def handle_ontology_exc(request: Request, exc: OntologyIsolationError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=400,
            title="Ontology Isolation Violation",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/ontology-isolation",
        )

    @application.exception_handler(DataLeakageError)
    async def handle_leakage_exc(request: Request, exc: DataLeakageError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=403,
            title="Data Leakage Guard Triggered",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/data-leakage",
        )

    @application.exception_handler(GroundTruthIsolationError)
    async def handle_truth_exc(request: Request, exc: GroundTruthIsolationError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=403,
            title="Ground Truth Isolation Violation",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/ground-truth-isolation",
        )

    @application.exception_handler(ProviderConfigError)
    async def handle_provider_exc(request: Request, exc: ProviderConfigError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=503,
            title="LLM Provider Unavailable",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/provider-unavailable",
        )

    @application.exception_handler(ModelBundleNotFoundError)
    async def handle_bundle_missing_exc(request: Request, exc: ModelBundleNotFoundError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=404,
            title="Model Bundle Not Found",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/model-bundle-not-found",
        )

    @application.exception_handler(ModelBundleValidationError)
    async def handle_bundle_invalid_exc(request: Request, exc: ModelBundleValidationError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=400,
            title="Invalid Model Bundle",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/model-bundle-invalid",
        )

    @application.exception_handler(FeatureValidationError)
    async def handle_feature_exc(request: Request, exc: FeatureValidationError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=422,
            title="Invalid Scoring Features",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/feature-invalid",
        )

    @application.exception_handler(ShapAdditivityError)
    async def handle_shap_additivity_exc(request: Request, exc: ShapAdditivityError) -> JSONResponse:
        logger.error(
            "SHAP additivity verification failed",
            extra={"extra_fields": {"error": str(exc)}},
        )
        return _problem_response(
            request,
            status_code=500,
            title="SHAP Additivity Verification Failed",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/shap-additivity-failed",
        )

    @application.exception_handler(ScoringResourceUnavailableError)
    async def handle_scoring_unavailable_exc(
        request: Request, exc: ScoringResourceUnavailableError
    ) -> JSONResponse:
        logger.warning(
            "Scoring resource unavailable",
            extra={"extra_fields": {"error": str(exc)}},
        )
        return _problem_response(
            request,
            status_code=503,
            title="Scoring Resource Unavailable",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/scoring-unavailable",
        )

    @application.exception_handler(TemporalConsistencyError)
    async def handle_temporal_consistency_exc(
        request: Request, exc: TemporalConsistencyError
    ) -> JSONResponse:
        logger.error(
            "Temporal consistency check failed",
            extra={"extra_fields": {"error": str(exc)}},
        )
        return _problem_response(
            request,
            status_code=500,
            title="Temporal Consistency Check Failed",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/temporal-inconsistency",
        )

    @application.exception_handler(ProvenanceMismatchError)
    async def handle_provenance_mismatch_exc(request: Request, exc: ProvenanceMismatchError) -> JSONResponse:
        logger.error(
            "Evidence provenance mismatch",
            extra={"extra_fields": {"error": str(exc)}},
        )
        return _problem_response(
            request,
            status_code=409,
            title="Evidence Provenance Mismatch",
            detail=str(exc),
            problem_type="https://aml-platform.local/errors/provenance-mismatch",
        )

    @application.exception_handler(AMLPlatformError)
    async def handle_aml_exc(request: Request, exc: AMLPlatformError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=500,
            title="AML Platform Error",
            detail=str(exc),
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_exc(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled API exception", extra={"extra_fields": {"error": str(exc)}})
        return _problem_response(
            request,
            status_code=500,
            title="Internal Server Error",
            detail="An unexpected server error occurred.",
        )

    api_prefix = "/api/v1"
    for r in (
        health.router,
        datasets.router,
        models.router,
        alerts.router,
        analyze.router,
        graph.router,
        investigations.router,
        reports.router,
        evaluation.router,
    ):
        application.include_router(r, prefix=api_prefix)

    return application


app = create_app()
