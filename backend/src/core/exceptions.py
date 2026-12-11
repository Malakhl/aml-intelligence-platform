"""Typed domain and infrastructure exceptions for the AML detection platform."""


class AMLPlatformError(Exception):
    """Base exception for all domain and platform errors."""


class ConfigurationError(AMLPlatformError):
    """Raised when required environment configuration or credentials are missing or invalid."""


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
