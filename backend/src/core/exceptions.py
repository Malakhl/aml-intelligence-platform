"""Typed domain and infrastructure exceptions for the AML detection platform."""

from typing import Literal


class AMLPlatformError(Exception):
    """Base exception for all domain and platform errors."""


class ConfigurationError(AMLPlatformError):
    """Raised when required environment configuration or credentials are missing or invalid."""


class StaleInvestigationError(AMLPlatformError):
    """Raised when an analyst decision is based on an outdated copy of an investigation."""


class DatasetIntegrityError(AMLPlatformError):
    """Raised when raw datasets fail existence, schema, duplicate-edge, or checksum checks."""


class OntologyIsolationError(AMLPlatformError):
    """Raised when PaySim and Elliptic graph semantics or ontologies are conflated."""


class DataLeakageError(AMLPlatformError):
    """Raised when temporal ordering, split boundaries, or target-label isolation are violated."""


class GroundTruthIsolationError(AMLPlatformError):
    """Raised when evaluation ground-truth data is improperly accessed by inference or agent layers."""


class ProviderConfigError(AMLPlatformError):
    """Raised when an LLM provider is misconfigured or invoked without required env settings."""


class ProviderRateLimitError(ProviderConfigError):
    """Raised when an LLM provider rejects a request with HTTP 429 (rate limit/quota)."""

    status_code: int = 429

    def __init__(
        self,
        message: str = "",
        *,
        retry_after_seconds: float | None = None,
        quota_scope: Literal["minute", "day", "unknown"] | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
        self.quota_scope = quota_scope


class ProviderRequestError(ProviderConfigError):
    """Raised when an LLM provider rejects a request as invalid (non-switchable 4xx)."""


class ProviderUnavailableError(ProviderConfigError):
    """Raised when an LLM provider is temporarily unreachable, times out, or returns 5xx."""

    def __init__(
        self,
        message: str = "",
        *,
        malformed_response: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        # True when the provider was reachable but its answer was unusable.
        self.malformed_response = malformed_response
        # HTTP status when the provider answered with a server error, otherwise None.
        self.status_code = status_code


class InvalidFeatureTrackError(ConfigurationError):
    """Raised when a requested feature track is not supported for the dataset."""


class ScoringError(AMLPlatformError):
    """Base error for the risk-evaluation (scoring and explainability) pipeline."""


class ModelBundleNotFoundError(ScoringError):
    """Raised when no trained model bundle exists for the requested scoring context."""


class ModelBundleValidationError(ScoringError):
    """Raised when a model bundle is incompatible with the requested scoring context."""


class FeatureValidationError(ScoringError, ValueError):
    """Raised when the input feature matrix is invalid for the loaded model."""


class ShapAdditivityError(ScoringError, ValueError):
    """Raised when TreeSHAP attributions do not reconstruct the model raw margin exactly."""


class ScoringResourceUnavailableError(ScoringError):
    """Raised when a scoring resource (model artifact or feature file) cannot be read now."""


class ProvenanceMismatchError(ScoringError):
    """Raised when ML features, graph focal elements, and split rows do not describe the same source record."""


class TemporalConsistencyError(ScoringError, ValueError):
    """Raised when the assessment timestep and the causal subgraph focal timestep disagree."""

